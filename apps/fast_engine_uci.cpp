#include <iostream>
#include <sstream>
#include <string>
#include <string_view>
#include <memory>
#include <cctype>
#include <iomanip>
#include <cmath>
#include <algorithm>
#include <thread>
#include <mutex>
#include <atomic>
#include <vector>
#include <filesystem>
#include <exception>
#include <stdexcept>
#include <utility>
#include <charconv>
#include <system_error>
#include <limits>

#include "chess.hpp"
#include "fast_engine/engine.hpp"
#include "fast_engine/config.hpp"
#include "fast_engine/evaluation.hpp"
#include "fast_engine/path_utils.hpp"
#include "fast_engine/tablebase.hpp"
#include "fast_engine/version.hpp"

using fast_engine::Engine;
using fast_engine::EngineConfig;
using fast_engine::EvalBackend;
using fast_engine::IterationCallback;
using fast_engine::IterationInfo;
using fast_engine::Score;
using fast_engine::SearchResult;

constexpr Score UCI_MATE_SCORE = ::fast_engine::MATE_SCORE;
constexpr Score UCI_MATE_BOUND = ::fast_engine::MATE_BOUND;

static bool parse_bool_option(std::string v)
{
    for (char &c : v)
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    if (v == "1" || v == "true" || v == "yes" || v == "on")
        return true;
    if (v == "0" || v == "false" || v == "no" || v == "off")
        return false;
    throw std::invalid_argument("expected boolean value");
}

static const char *eval_backend_uci_name(EvalBackend backend) noexcept
{
    switch (backend)
    {
    case EvalBackend::NeuralSimple:
        return "neural_simple";
    case EvalBackend::NeuralAccum:
        return "neural_accum";
    case EvalBackend::NeuralQuant:
        return "neural_quant";
    case EvalBackend::NeuralQuantAccum:
        return "neural_quant_accum";
    case EvalBackend::NeuralHalfkp:
        return "neural_halfkp";
    case EvalBackend::NeuralHalfkpQuant:
        return "neural_halfkp_quant";
    case EvalBackend::NeuralHalfkpQuantAccum:
        return "neural_halfkp_quant_accum";
    case EvalBackend::NeuralDummy:
        return "neural_dummy";
    case EvalBackend::Hce:
    default:
        return "hce";
    }
}

static bool backend_uses_float_model(EvalBackend backend) noexcept
{
    return backend == EvalBackend::NeuralSimple ||
           backend == EvalBackend::NeuralAccum ||
           backend == EvalBackend::NeuralHalfkp;
}

static bool backend_uses_quant_model(EvalBackend backend) noexcept
{
    return backend == EvalBackend::NeuralQuant ||
           backend == EvalBackend::NeuralQuantAccum ||
           backend == EvalBackend::NeuralHalfkpQuant ||
           backend == EvalBackend::NeuralHalfkpQuantAccum;
}

static bool backend_uses_halfkp_float_model(EvalBackend backend) noexcept
{
    return backend == EvalBackend::NeuralHalfkp;
}

static bool backend_uses_halfkp_quant_model(EvalBackend backend) noexcept
{
    return backend == EvalBackend::NeuralHalfkpQuant ||
           backend == EvalBackend::NeuralHalfkpQuantAccum;
}

static bool backend_uses_external_model(EvalBackend backend) noexcept
{
    return backend_uses_float_model(backend) ||
           backend_uses_quant_model(backend);
}

static bool option_changes_static_eval(const std::string &name) noexcept
{
    return name == "EvalBackend" ||
           name == "NeuralModelPath" ||
           name == "NeuralEndgameFallback" ||
           name == "NeuralEndgameMaterialLimit" ||
           name == "NeuralPawnOnlyFallback" ||
           name == "MaterialScale" ||
           name == "ImbalanceScale" ||
           name == "KingCrowdingScale" ||
           name == "MobilityScale" ||
           name == "XRayScale" ||
           name == "SpaceScale" ||
           name == "OutpostScale" ||
           name == "ClosednessScale" ||
           name == "PawnStructureScale" ||
           name == "PassedPawnScale" ||
           name == "ComplexityScale" ||
           name == "RookActivityScale" ||
           name == "KingSafetyScale" ||
           name == "BishopPairScale" ||
           name == "PSTScale" ||
           name == "UseStockPST" ||
           name == "ThreatTerm" ||
           name == "QueenVulnerabilityScale" ||
           name == "TempoBonus" ||
           name == "EnableEndgameScaling";
}

// Score formatting.

static bool score_to_mate_moves(Score score, int &mate_moves_out)
{
    if (score > UCI_MATE_BOUND)
    {
        const long long distance_plies = static_cast<long long>(UCI_MATE_SCORE - score);
        mate_moves_out = static_cast<int>((distance_plies + 1) / 2);
        return true;
    }
    if (score < -UCI_MATE_BOUND)
    {
        const long long distance_plies = static_cast<long long>(UCI_MATE_SCORE + score);
        mate_moves_out = -static_cast<int>((distance_plies + 1) / 2);
        return true;
    }
    return false;
}

static void append_uci_score(std::ostringstream &info, Score score)
{
    int mate_moves = 0;
    if (score_to_mate_moves(score, mate_moves))
    {
        info << " score mate " << mate_moves;
    }
    else
    {
        info << " score cp " << static_cast<int>(score);
    }
}

// UCI output can come from the main thread and the search thread.

struct UciIO
{
    std::mutex mutex;

    void log(const std::string &line)
    {
        std::lock_guard<std::mutex> lock(mutex);
        std::cerr << line << std::endl;
    }

    void send(const std::string &line)
    {
        std::lock_guard<std::mutex> lock(mutex);
        std::cout << line << std::endl;
    }
};

static bool model_loaded_for_backend(EvalBackend backend) noexcept;
static bool load_model_for_backend(EvalBackend backend, const std::string &path, std::string &error);

static std::string resolved_model_path_for_load(const std::string &path)
{
    const std::filesystem::path resolved = fast_engine::resolve_model_path_upward(path);
    return resolved.empty() ? path : resolved.string();
}

static bool ensure_neural_model_loaded_for_config(const EngineConfig &config, UciIO *io = nullptr)
{
    if (!backend_uses_external_model(config.eval_backend))
        return true;

    const std::string *loaded_path = nullptr;
    if (backend_uses_halfkp_float_model(config.eval_backend))
        loaded_path = &fast_engine::neural_halfkp_model_path();
    else if (backend_uses_halfkp_quant_model(config.eval_backend))
        loaded_path = &fast_engine::neural_halfkp_quant_model_path();
    else if (backend_uses_float_model(config.eval_backend))
        loaded_path = &fast_engine::neural_simple_model_path();
    else if (backend_uses_quant_model(config.eval_backend))
        loaded_path = &fast_engine::neural_quant_model_path();

    if (model_loaded_for_backend(config.eval_backend) &&
        loaded_path &&
        *loaded_path == resolved_model_path_for_load(config.neural_model_path))
        return true;
    if (config.neural_model_path.empty())
        return false;

    std::string error;
    const std::string resolved_path = resolved_model_path_for_load(config.neural_model_path);
    if (load_model_for_backend(config.eval_backend, resolved_path, error))
    {
        if (io)
            io->send("info string NeuralModelPath loaded " + resolved_path);
        return true;
    }

    if (io)
        io->send("info string NeuralModelPath load failed: " + error);
    return false;
}

static bool model_loaded_for_backend(EvalBackend backend) noexcept
{
    if (backend_uses_float_model(backend))
    {
        if (backend_uses_halfkp_float_model(backend))
            return fast_engine::neural_halfkp_model_loaded();
        return fast_engine::neural_simple_model_loaded();
    }
    if (backend_uses_quant_model(backend))
    {
        if (backend_uses_halfkp_quant_model(backend))
            return fast_engine::neural_halfkp_quant_model_loaded();
        return fast_engine::neural_quant_model_loaded();
    }
    return true;
}

static bool load_model_for_backend(EvalBackend backend, const std::string &path, std::string &error)
{
    if (backend_uses_float_model(backend))
    {
        if (backend_uses_halfkp_float_model(backend))
            return fast_engine::load_neural_halfkp_model(path, error);
        return fast_engine::load_neural_simple_model(path, error);
    }
    if (backend_uses_quant_model(backend))
    {
        if (backend_uses_halfkp_quant_model(backend))
            return fast_engine::load_neural_halfkp_quant_model(path, error);
        return fast_engine::load_neural_quant_model(path, error);
    }
    error.clear();
    return true;
}

// Iteration "info" output.

static void print_iteration_info(UciIO &io, const IterationInfo &iter)
{
    std::ostringstream info;
    info << "info depth " << iter.depth;
    append_uci_score(info, iter.score);
    info << " nodes " << iter.nodes;
    info << " time " << static_cast<int>(std::llround(iter.time_seconds * 1000.0));
    info << " nps " << static_cast<long long>(std::llround(iter.nps));
    if (!iter.pv_uci.empty())
        info << " pv " << iter.pv_uci;
    io.send(info.str());
}

// Trim helpers.

static std::string ltrim(const std::string &s)
{
    std::size_t i = 0;
    while (i < s.size() && std::isspace(static_cast<unsigned char>(s[i])))
        ++i;
    return s.substr(i);
}

static std::string rtrim(const std::string &s)
{
    if (s.empty())
        return s;
    std::size_t i = s.size();
    while (i > 0 && std::isspace(static_cast<unsigned char>(s[i - 1])))
        --i;
    return s.substr(0, i);
}

static std::string trim(const std::string &s)
{
    return rtrim(ltrim(s));
}

static bool is_uci_command(const std::string &line, const std::string_view command) noexcept
{
    return line.size() >= command.size() &&
           line.compare(0, command.size(), command) == 0 &&
           (line.size() == command.size() ||
            std::isspace(static_cast<unsigned char>(line[command.size()])));
}

static bool valid_fen_board_layout(const std::string_view layout) noexcept
{
    int ranks = 1;
    int files = 0;
    for (const char c : layout)
    {
        if (c == '/')
        {
            if (files != 8 || ranks >= 8)
                return false;
            ++ranks;
            files = 0;
        }
        else if (c >= '1' && c <= '8')
        {
            files += c - '0';
            if (files > 8)
                return false;
        }
        else if (std::string_view("pnbrqkPNBRQK").find(c) != std::string_view::npos)
        {
            if (++files > 8)
                return false;
        }
        else
            return false;
    }
    return ranks == 8 && files == 8;
}

static bool valid_fen_counter(const std::string_view text, int minimum, int maximum) noexcept
{
    if (text.empty())
        return false;
    int value = 0;
    const auto parsed = std::from_chars(text.data(), text.data() + text.size(), value);
    if (parsed.ec != std::errc{} || parsed.ptr != text.data() + text.size() ||
        value < minimum || value > maximum)
        return false;
    return true;
}

static bool validate_position_board(const chess::Board &board, std::string &error)
{
    using chess::Color;
    using chess::Piece;
    using chess::PieceType;
    using chess::Square;

    for (const Color color : {Color::WHITE, Color::BLACK})
    {
        if (board.pieces(PieceType::KING, color).count() != 1)
        {
            error = "FEN must contain exactly one king per side";
            return false;
        }

        const int pawns = board.pieces(PieceType::PAWN, color).count();
        const int knights = board.pieces(PieceType::KNIGHT, color).count();
        const int bishops = board.pieces(PieceType::BISHOP, color).count();
        const int rooks = board.pieces(PieceType::ROOK, color).count();
        const int queens = board.pieces(PieceType::QUEEN, color).count();
        if (pawns > 8 || board.us(color).count() > 16)
        {
            error = "FEN contains impossible piece counts";
            return false;
        }

        const int promoted_material = std::max(0, knights - 2) +
                                      std::max(0, bishops - 2) +
                                      std::max(0, rooks - 2) +
                                      std::max(0, queens - 1);
        if (promoted_material > 8 - pawns)
        {
            error = "FEN contains more promoted material than missing pawns allow";
            return false;
        }
    }

    constexpr std::uint64_t BACK_RANKS = 0xFF000000000000FFULL;
    if (board.pieces(PieceType::PAWN).getBits() & BACK_RANKS)
    {
        error = "FEN contains a pawn on a promotion rank";
        return false;
    }

    const Square white_king = board.kingSq(Color::WHITE);
    const Square black_king = board.kingSq(Color::BLACK);
    if (static_cast<bool>(chess::attacks::king(white_king) & chess::Bitboard::fromSquare(black_king)))
    {
        error = "FEN kings may not be adjacent";
        return false;
    }

    const bool white_in_check = board.isAttacked(white_king, Color::BLACK);
    const bool black_in_check = board.isAttacked(black_king, Color::WHITE);
    if (white_in_check && black_in_check)
    {
        error = "FEN has both kings in check";
        return false;
    }
    if ((board.sideToMove() == Color::WHITE && black_in_check) ||
        (board.sideToMove() == Color::BLACK && white_in_check))
    {
        error = "FEN leaves the side not to move in check";
        return false;
    }

    if (!board.chess960())
    {
        const auto rights = board.castlingRights();
        for (const Color color : {Color::WHITE, Color::BLACK})
        {
            const Square king_home = Square(Square::SQ_E1).relative_square(color);
            for (const auto side : {chess::Board::CastlingRights::Side::KING_SIDE,
                                    chess::Board::CastlingRights::Side::QUEEN_SIDE})
            {
                if (!rights.has(color, side))
                    continue;
                const Square rook_home(rights.getRookFile(color, side), king_home.rank());
                if (board.at(king_home) != Piece(PieceType::KING, color) ||
                    board.at(rook_home) != Piece(PieceType::ROOK, color))
                {
                    error = "FEN castling rights do not match king and rook placement";
                    return false;
                }
            }
        }
    }

    return true;
}

// UCI option handling.

static void handle_setoption(const std::string &line,
                             EngineConfig &config,
                             std::unique_ptr<Engine> &engine,
                             UciIO &io)
{
    std::string rest = line.substr(std::string("setoption").size());
    rest = trim(rest);
    if (rest.rfind("name ", 0) != 0)
        return;

    rest = rest.substr(5); // skip "name "

    std::string name;
    std::string value;

    std::size_t value_pos = rest.find(" value ");
    if (value_pos == std::string::npos)
    {
        name = trim(rest);
        value.clear();
    }
    else
    {
        name = trim(rest.substr(0, value_pos));
        value = trim(rest.substr(value_pos + 7));
    }

    auto to_lower = [](std::string s)
    {
        for (char &c : s)
            c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        return s;
    };

    if (name == "SearchDepth")
    {
        if (!value.empty())
            config.search_depth = std::clamp(std::stoi(value), 1, 20);
    }
    else if (name == "EvalBackend")
    {
        if (!value.empty())
        {
            const std::string v = to_lower(value);
            if (v == "hce")
                config.eval_backend = EvalBackend::Hce;
            else if (v == "neural_dummy" || v == "neuraldummy")
                config.eval_backend = EvalBackend::NeuralDummy;
            else if (v == "neural_simple" || v == "neuralsimple")
            {
                config.eval_backend = EvalBackend::NeuralSimple;
                if (!model_loaded_for_backend(config.eval_backend))
                    io.send("info string EvalBackend neural_simple selected but no NeuralModelPath is loaded");
            }
            else if (v == "neural_accum" || v == "neuralaccum")
            {
                config.eval_backend = EvalBackend::NeuralAccum;
                if (!model_loaded_for_backend(config.eval_backend))
                    io.send("info string EvalBackend neural_accum selected but no NeuralModelPath is loaded");
            }
            else if (v == "neural_quant" || v == "neuralquant")
            {
                config.eval_backend = EvalBackend::NeuralQuant;
                if (!model_loaded_for_backend(config.eval_backend))
                    io.send("info string EvalBackend neural_quant selected but no quantized NeuralModelPath is loaded");
            }
            else if (v == "neural_quant_accum" || v == "neuralquantaccum")
            {
                config.eval_backend = EvalBackend::NeuralQuantAccum;
                if (!model_loaded_for_backend(config.eval_backend))
                    io.send("info string EvalBackend neural_quant_accum selected but no quantized NeuralModelPath is loaded");
            }
            else if (v == "neural_halfkp" || v == "neuralhalfkp")
            {
                config.eval_backend = EvalBackend::NeuralHalfkp;
                if (!model_loaded_for_backend(config.eval_backend))
                    io.send("info string EvalBackend neural_halfkp selected but no HalfKP NeuralModelPath is loaded");
            }
            else if (v == "neural_halfkp_quant" || v == "neuralhalfkpquant")
            {
                config.eval_backend = EvalBackend::NeuralHalfkpQuant;
                if (!model_loaded_for_backend(config.eval_backend))
                    io.send("info string EvalBackend neural_halfkp_quant selected but no HalfKP quantized NeuralModelPath is loaded");
            }
            else if (v == "neural_halfkp_quant_accum" || v == "neuralhalfkpquantaccum")
            {
                config.eval_backend = EvalBackend::NeuralHalfkpQuantAccum;
                if (!model_loaded_for_backend(config.eval_backend))
                    io.send("info string EvalBackend neural_halfkp_quant_accum selected but no HalfKP quantized NeuralModelPath is loaded");
            }
            else
                throw std::invalid_argument("unknown EvalBackend value");
        }
    }
    else if (name == "NeuralModelPath")
    {
        if (value.empty())
        {
            fast_engine::unload_neural_simple_model();
            fast_engine::unload_neural_quant_model();
            fast_engine::unload_neural_halfkp_model();
            fast_engine::unload_neural_halfkp_quant_model();
            config.neural_model_path.clear();
            io.send("info string NeuralModelPath cleared");
        }
        else
        {
            config.neural_model_path = value;
            if (backend_uses_external_model(config.eval_backend))
            {
                std::string error;
                const std::string resolved_path = resolved_model_path_for_load(value);
                if (load_model_for_backend(config.eval_backend, resolved_path, error))
                    io.send("info string NeuralModelPath loaded " + resolved_path);
                else
                    io.send("info string NeuralModelPath load failed: " + error);
            }
            else
            {
                io.send("info string NeuralModelPath set " + value);
            }
        }
    }
    else if (name == "NeuralEndgameFallback")
    {
        if (!value.empty())
            config.neural_endgame_fallback = parse_bool_option(value);
    }
    else if (name == "NeuralEndgameMaterialLimit")
    {
        if (!value.empty())
        {
            int v = std::stoi(value);
            v = std::max(0, std::min(40, v));
            config.neural_endgame_material_limit = v;
        }
    }
    else if (name == "NeuralPawnOnlyFallback")
    {
        if (!value.empty())
            config.neural_pawn_only_fallback = parse_bool_option(value);
    }
    else if (name == "NeuralAccumulatorCheck")
    {
        if (!value.empty())
            config.neural_accumulator_check = parse_bool_option(value);
    }
    else if (name == "SyzygyPath")
    {
        config.syzygy_path = value;
    }
    else if (name == "SyzygyProbeLimit")
    {
        if (!value.empty())
        {
            int v = std::stoi(value);
            v = std::max(0, std::min(7, v));
            config.syzygy_probe_limit = v;
        }
    }
    else if (name == "SyzygyRootProbe")
    {
        if (!value.empty())
            config.syzygy_root_probe = parse_bool_option(value);
    }
    else if (name == "MaterialScale")
    {
        if (!value.empty())
        {
            int v = std::stoi(value);
            v = std::max(0, std::min(300, v));
            config.eval.material = static_cast<double>(v) / 100.0;
        }
    }
    else if (name == "ImbalanceScale")
    {
        if (!value.empty())
        {
            int v = std::stoi(value);
            v = std::max(0, std::min(300, v));
            config.eval.imbalance = static_cast<double>(v) / 100.0;
        }
    }
    else if (name == "KingCrowdingScale")
    {
        if (!value.empty())
        {
            int v = std::stoi(value);
            v = std::max(0, std::min(300, v));
            config.eval.king_crowding = static_cast<double>(v) / 100.0;
        }
    }
    else if (name == "MobilityScale")
    {
        if (!value.empty())
        {
            int v = std::stoi(value);
            v = std::max(0, std::min(300, v));
            config.eval.mobility = static_cast<double>(v) / 100.0;
        }
    }
    else if (name == "XRayScale")
    {
        if (!value.empty())
        {
            int v = std::stoi(value);
            v = std::max(0, std::min(300, v));
            config.eval.xray_pins = static_cast<double>(v) / 100.0;
        }
    }
    else if (name == "SpaceScale")
    {
        if (!value.empty())
        {
            int v = std::stoi(value);
            v = std::max(0, std::min(300, v));
            config.eval.space = static_cast<double>(v) / 100.0;
        }
    }
    else if (name == "OutpostScale")
    {
        if (!value.empty())
        {
            int v = std::stoi(value);
            v = std::max(0, std::min(300, v));
            config.eval.outposts = static_cast<double>(v) / 100.0;
        }
    }
    else if (name == "ClosednessScale")
    {
        if (!value.empty())
        {
            int v = std::stoi(value);
            v = std::max(0, std::min(300, v));
            config.eval.closedness = static_cast<double>(v) / 100.0;
        }
    }
    else if (name == "PawnStructureScale")
    {
        if (!value.empty())
        {
            int v = std::stoi(value);
            v = std::max(0, std::min(300, v));
            config.eval.pawn_structure = static_cast<double>(v) / 100.0;
        }
    }
    else if (name == "PassedPawnScale")
    {
        if (!value.empty())
        {
            int v = std::stoi(value);
            v = std::max(0, std::min(300, v));
            config.eval.passed_pawns = static_cast<double>(v) / 100.0;
        }
    }
    else if (name == "ComplexityScale")
    {
        if (!value.empty())
        {
            int v = std::stoi(value);
            v = std::max(0, std::min(300, v));
            config.eval.complexity = static_cast<double>(v) / 100.0;
        }
    }
    else if (name == "RookActivityScale")
    {
        if (!value.empty())
        {
            int v = std::stoi(value);
            v = std::max(0, std::min(300, v));
            config.eval.rook_activity = static_cast<double>(v) / 100.0;
        }
    }
    else if (name == "KingSafetyScale")
    {
        if (!value.empty())
        {
            int v = std::stoi(value);
            v = std::max(0, std::min(300, v));
            config.eval.king_safety = static_cast<double>(v) / 100.0;
        }
    }
    else if (name == "BishopPairScale")
    {
        if (!value.empty())
        {
            int v = std::stoi(value);
            v = std::max(0, std::min(300, v));
            config.eval.bishop_pair_bad_bishop = static_cast<double>(v) / 100.0;
        }
    }
    else if (name == "PSTScale")
    {
        if (!value.empty())
        {
            int v = std::stoi(value);
            v = std::max(0, std::min(300, v));
            config.eval.pst = static_cast<double>(v) / 100.0;
        }
    }
    else if (name == "ThreatTerm")
    {
        if (!value.empty())
        {
            int v = std::stoi(value);
            v = std::max(0, std::min(300, v));
            config.eval.threats = static_cast<double>(v) / 100.0;
        }
    }
    else if (name == "QueenVulnerabilityScale")
    {
        if (!value.empty())
        {
            int v = std::stoi(value);
            v = std::max(0, std::min(300, v));
            config.eval.queen_vulnerability = static_cast<double>(v) / 100.0;
        }
    }
    else if (name == "UseStockPST")
    {
        if (!value.empty())
            config.eval.use_stock_pst = parse_bool_option(value);
    }
    else if (name == "EnableEndgameScaling")
    {
        if (!value.empty())
            config.enable_endgame_scaling = parse_bool_option(value);
    }
    else if (name == "TempoBonus")
    {
        if (!value.empty())
        {
            int v = std::stoi(value);
            v = std::max(0, std::min(50, v));
            config.tempo_bonus_cp = v;
        }
    }
    else if (name == "UseQuiescence")
    {
        if (!value.empty())
            config.use_quiescence = parse_bool_option(value);
    }

    else if (name == "UseRazoring")
    {
        if (!value.empty())
            config.use_razoring = parse_bool_option(value);
    }
    else if (name == "RazorMarginD2")
    {
        if (!value.empty())
        {
            int v = std::stoi(value);
            v = std::max(0, std::min(3000, v));
            config.razor_margin_d2 = v;
        }
    }
    else if (name == "RazorMarginD3")
    {
        if (!value.empty())
        {
            int v = std::stoi(value);
            v = std::max(0, std::min(5000, v));
            config.razor_margin_d3 = v;
        }
    }

    else if (name == "UseHistoryHeuristic")
    {
        if (!value.empty())
            config.use_history_heuristic = parse_bool_option(value);
    }
    else if (name == "UseCaptureHistory")
    {
        if (!value.empty())
            config.use_capture_history = parse_bool_option(value);
    }
    else if (name == "UseContinuationHistory")
    {
        if (!value.empty())
            config.use_continuation_history = parse_bool_option(value);
    }
    else if (name == "UseProbCut")
    {
        if (!value.empty())
            config.use_probcut = parse_bool_option(value);
    }
    else if (name == "GoodCaptureSEEThreshold")
    {
        if (!value.empty())
        {
            int v = std::stoi(value);
            v = std::max(-100, std::min(100, v));
            config.good_capture_see_threshold_cp = v;
        }
    }
    else if (name == "BadCapturePenalty")
    {
        if (!value.empty())
        {
            int v = std::stoi(value);
            v = std::max(0, std::min(250, v));
            config.bad_capture_penalty_cp = v;
        }
    }
    else if (name == "HistoryBonusMult")
    {
        if (!value.empty())
        {
            int v = std::stoi(value);
            v = std::max(0, std::min(300, v));
            config.history_ordering_mult = static_cast<double>(v) / 100.0;
        }
    }
    else if (name == "ContinuationBonusMult")
    {
        if (!value.empty())
        {
            int v = std::stoi(value);
            v = std::max(0, std::min(300, v));
            config.continuation_ordering_mult = static_cast<double>(v) / 100.0;
        }
    }
    else if (name == "HistoryCutoffBonus")
    {
        // 0..300 -> 0.00x .. 3.00x
        if (!value.empty())
        {
            int v = std::stoi(value);
            v = std::max(0, std::min(300, v));
            config.history_cutoff_bonus_mult = static_cast<double>(v) / 100.0;
        }
    }
    else if (name == "HistoryNegUpdate")
    {
        // 0..300 -> 0.00x .. 3.00x
        if (!value.empty())
        {
            int v = std::stoi(value);
            v = std::max(0, std::min(300, v));
            config.history_neg_update_mult = static_cast<double>(v) / 100.0;
        }
    }
    else if (name == "ContCutoffBonus")
    {
        // 0..300 -> 0.00x .. 3.00x
        if (!value.empty())
        {
            int v = std::stoi(value);
            v = std::max(0, std::min(300, v));
            config.cont_cutoff_bonus_mult = static_cast<double>(v) / 100.0;
        }
    }
    else if (name == "ContNegUpdate")
    {
        // 0..300 -> 0.00x .. 3.00x
        if (!value.empty())
        {
            int v = std::stoi(value);
            v = std::max(0, std::min(300, v));
            config.cont_neg_update_mult = static_cast<double>(v) / 100.0;
        }
    }
    else if (name == "LMRHistoryRelief")
    {
        // 0..300 -> 0.00x .. 3.00x
        if (!value.empty())
        {
            int v = std::stoi(value);
            v = std::max(0, std::min(300, v));
            config.lmr_history_relief_mult = static_cast<double>(v) / 100.0;
        }
    }
    else if (name == "LMRHistoryPenalty")
    {
        // 0..300 -> 0.00x .. 3.00x
        if (!value.empty())
        {
            int v = std::stoi(value);
            v = std::max(0, std::min(300, v));
            config.lmr_history_penalty_mult = static_cast<double>(v) / 100.0;
        }
    }
    else if (name == "LMRBase")
    {
        // 0..300 -> 0.00x .. 3.00x
        if (!value.empty())
        {
            int v = std::stoi(value);
            v = std::max(0, std::min(300, v));
            config.lmr_base_mult = static_cast<double>(v) / 100.0;
        }
    }
    else if (name == "LMRSlope")
    {
        // 0..300 -> 0.00x .. 3.00x
        if (!value.empty())
        {
            int v = std::stoi(value);
            v = std::max(0, std::min(300, v));
            config.lmr_slope_mult = static_cast<double>(v) / 100.0;
        }
    }

    else if (name == "CaptureHistoryMult")
    {
        if (!value.empty())
        {
            int v = std::stoi(value);
            v = std::max(0, std::min(3, v));
            config.capture_history_ordering_mult = v;
        }
    }
    else if (name == "UseNullMovePruning")
    {
        config.use_null_move_pruning = parse_bool_option(value);
    }
    else if (name == "UseMoveCountPruning")
    {
        config.use_move_count_pruning = parse_bool_option(value);
    }
    else if (name == "UseCorrectionHistory")
    {
        config.use_correction_history = parse_bool_option(value);
    }
    else if (name == "CorrectionHistoryScale")
    {
        if (!value.empty())
        {
            int v = std::stoi(value);
            v = std::max(0, std::min(200, v));
            config.correction_history_scale = static_cast<double>(v) / 100.0;
        }
    }
    else if (name == "Hash")
    {
        if (!value.empty())
        {
            int mb = std::clamp(std::stoi(value), 1, 4096);
            if (engine)
                engine->resizeTT_MB(static_cast<std::size_t>(mb));
            config.hash_mb = mb;
        }
    }
    else if (name == "MaxDepthTimed")
    {
        if (!value.empty())
            config.max_depth_timed = std::clamp(std::stoi(value), 1, 128);
    }
    else if (name == "MoveOverhead")
    {
        if (!value.empty())
            config.move_overhead_ms = std::clamp(std::stoi(value), 0, 2000);
    }
    else if (name == "Ponder")
    {
        if (!value.empty())
            config.ponder = parse_bool_option(value);
    }

    if (engine)
    {
        engine->setConfig(config);
        if (option_changes_static_eval(name))
        {
            engine->clearTT();
            fast_engine::clear_eval_cache();
        }
    }
}

static bool neural_backend_ready(const EngineConfig &config, UciIO &io)
{
    if (!backend_uses_external_model(config.eval_backend))
        return true;
    if (ensure_neural_model_loaded_for_config(config, &io))
        return true;
    io.send("info string selected neural backend requires a valid NeuralModelPath before go");
    return false;
}

struct AccumulatorSelfTest
{
    int checks = 0;
    int failures = 0;
    fast_engine::NeuralAccumulatorStats stats{};
    std::vector<std::string> messages;
};

static EngineConfig accumulator_test_config(const EngineConfig &config, EvalBackend backend)
{
    EngineConfig cfg = config;
    cfg.eval_backend = backend;
    cfg.neural_endgame_fallback = false;
    cfg.neural_accumulator_check = false;
    return cfg;
}

static bool check_accumulator_position(const std::string &label,
                                       const chess::Board &board,
                                       const EngineConfig &accum_cfg,
                                       const EngineConfig &stateless_cfg,
                                       fast_engine::NeuralAccumulator &accum,
                                       AccumulatorSelfTest &test)
{
    fast_engine::clear_eval_cache();
    const Score accum_score = fast_engine::evaluate_white_pov_with_accumulator(board, accum_cfg, &accum, &test.stats);

    fast_engine::clear_eval_cache();
    const Score stateless_score = fast_engine::evaluate_white_pov_with_config(board, stateless_cfg);

    ++test.checks;
    const int diff = std::abs(static_cast<int>(accum_score) - static_cast<int>(stateless_score));
    const bool hash_match = fast_engine::neural_accumulator_matches(board, accum_cfg, accum);
    if (diff <= 1 && hash_match)
        return true;

    ++test.failures;
    if (test.messages.size() < 12)
    {
        std::ostringstream msg;
        msg << label << " accum=" << accum_score
            << " stateless=" << stateless_score
            << " hash_match=" << (hash_match ? 1 : 0);
        test.messages.push_back(msg.str());
    }
    return false;
}

static bool apply_accumulator_test_move(chess::Board &board,
                                        const chess::Move &move,
                                        fast_engine::NeuralAccumulator &accum,
                                        const EngineConfig &accum_cfg,
                                        const EngineConfig &stateless_cfg,
                                        const std::string &label,
                                        AccumulatorSelfTest &test)
{
    fast_engine::NeuralAccumulator child{};
    if (!fast_engine::update_neural_accumulator_for_move(accum, board, move, accum_cfg, child, &test.stats))
    {
        ++test.failures;
        if (test.messages.size() < 12)
            test.messages.push_back(label + " failed to update accumulator delta");
        return false;
    }

    board.makeMove(move);
    child.board_hash = board.hash();
    accum = child;
    return check_accumulator_position(label, board, accum_cfg, stateless_cfg, accum, test);
}

static bool run_single_move_accumulator_case(const std::string &label,
                                             const std::string &fen,
                                             const std::string &uci_move,
                                             const EngineConfig &accum_cfg,
                                             const EngineConfig &stateless_cfg,
                                             AccumulatorSelfTest &test)
{
    chess::Board board(fen);
    fast_engine::NeuralAccumulator accum{};
    fast_engine::refresh_neural_accumulator_for_config(board, accum_cfg, accum, &test.stats);
    check_accumulator_position(label + " root", board, accum_cfg, stateless_cfg, accum, test);

    const chess::Move move = chess::uci::uciToMove(board, uci_move);
    if (move == chess::Move::NO_MOVE)
    {
        ++test.failures;
        if (test.messages.size() < 12)
            test.messages.push_back(label + " could not parse legal move " + uci_move);
        return false;
    }

    return apply_accumulator_test_move(board, move, accum, accum_cfg, stateless_cfg, label + " " + uci_move, test);
}

static std::uint64_t next_accumulator_test_rng(std::uint64_t &state) noexcept
{
    state = state * 6364136223846793005ULL + 1442695040888963407ULL;
    return state;
}

static bool run_random_accumulator_sequence(const EngineConfig &accum_cfg,
                                            const EngineConfig &stateless_cfg,
                                            AccumulatorSelfTest &test)
{
    chess::Board board;
    fast_engine::NeuralAccumulator accum{};
    fast_engine::refresh_neural_accumulator_for_config(board, accum_cfg, accum, &test.stats);
    check_accumulator_position("random root", board, accum_cfg, stateless_cfg, accum, test);

    std::vector<chess::Move> moves;
    std::vector<fast_engine::NeuralAccumulator> parents;
    std::uint64_t rng = 0xC0FFEE1234ABCDEFULL;

    for (int ply = 0; ply < 160; ++ply)
    {
        chess::Movelist legal;
        chess::movegen::legalmoves(legal, board);
        if (legal.empty())
            break;

        const int index = static_cast<int>((next_accumulator_test_rng(rng) >> 32) % static_cast<std::uint64_t>(legal.size()));
        const chess::Move move = legal[index];
        parents.push_back(accum);
        moves.push_back(move);
        if (!apply_accumulator_test_move(board, move, accum, accum_cfg, stateless_cfg, "random make ply " + std::to_string(ply), test))
            return false;
    }

    for (int i = static_cast<int>(moves.size()) - 1; i >= 0; --i)
    {
        board.unmakeMove(moves[static_cast<std::size_t>(i)]);
        accum = parents[static_cast<std::size_t>(i)];
        check_accumulator_position("random unmake ply " + std::to_string(i), board, accum_cfg, stateless_cfg, accum, test);
    }

    return test.failures == 0;
}

static bool run_neural_accumulator_selftest(const EngineConfig &config, UciIO &io)
{
    EvalBackend accum_backend = config.eval_backend;
    if (!fast_engine::neural_accumulator_backend_active(config))
        accum_backend = EvalBackend::NeuralQuantAccum;

    EvalBackend stateless_backend = EvalBackend::NeuralSimple;
    switch (accum_backend)
    {
    case EvalBackend::NeuralHalfkpQuantAccum:
        stateless_backend = EvalBackend::NeuralHalfkpQuant;
        break;
    case EvalBackend::NeuralQuantAccum:
        stateless_backend = EvalBackend::NeuralQuant;
        break;
    case EvalBackend::NeuralAccum:
    default:
        accum_backend = EvalBackend::NeuralAccum;
        stateless_backend = EvalBackend::NeuralSimple;
        break;
    }

    const EngineConfig accum_cfg = accumulator_test_config(config, accum_backend);
    const EngineConfig stateless_cfg = accumulator_test_config(config, stateless_backend);
    if (!neural_backend_ready(accum_cfg, io))
    {
        io.send("info string nnaccumtest failed could not load configured neural model");
        return false;
    }

    AccumulatorSelfTest test{};

    run_single_move_accumulator_case("startpos quiet",
                                     chess::constants::STARTPOS,
                                     "e2e4",
                                     accum_cfg,
                                     stateless_cfg,
                                     test);
    run_single_move_accumulator_case("capture",
                                     "4k3/8/8/3p4/4P3/8/8/4K3 w - - 0 1",
                                     "e4d5",
                                     accum_cfg,
                                     stateless_cfg,
                                     test);
    run_single_move_accumulator_case("en passant",
                                     "4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1",
                                     "e5d6",
                                     accum_cfg,
                                     stateless_cfg,
                                     test);
    run_single_move_accumulator_case("white kingside castle",
                                     "r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1",
                                     "e1g1",
                                     accum_cfg,
                                     stateless_cfg,
                                     test);
    run_single_move_accumulator_case("black queenside castle",
                                     "r3k2r/8/8/8/8/8/8/R3K2R b KQkq - 0 1",
                                     "e8c8",
                                     accum_cfg,
                                     stateless_cfg,
                                     test);

    for (const std::string promo : {"q", "r", "b", "n"})
    {
        run_single_move_accumulator_case("white promotion " + promo,
                                         "r3k3/6P1/8/8/8/8/8/4K3 w - - 0 1",
                                         "g7g8" + promo,
                                         accum_cfg,
                                         stateless_cfg,
                                         test);
        run_single_move_accumulator_case("white capture promotion " + promo,
                                         "4k2r/6P1/8/8/8/8/8/4K3 w - - 0 1",
                                         "g7h8" + promo,
                                         accum_cfg,
                                         stateless_cfg,
                                         test);
        run_single_move_accumulator_case("black promotion " + promo,
                                         "4k3/8/8/8/8/8/6p1/4K2R b - - 0 1",
                                         "g2g1" + promo,
                                         accum_cfg,
                                         stateless_cfg,
                                         test);
        run_single_move_accumulator_case("black capture promotion " + promo,
                                         "4k3/8/8/8/8/8/6p1/4K2R b - - 0 1",
                                         "g2h1" + promo,
                                         accum_cfg,
                                         stateless_cfg,
                                         test);
    }

    run_random_accumulator_sequence(accum_cfg, stateless_cfg, test);

    for (const std::string &message : test.messages)
        io.send("info string nnaccumtest " + message);

    std::ostringstream summary;
    summary << "info string nnaccumtest "
            << (test.failures == 0 ? "ok" : "failed")
            << " checks=" << test.checks
            << " failures=" << test.failures
            << " refreshes=" << test.stats.refreshes
            << " invalid=" << test.stats.invalid_fallbacks
            << " deltas=" << test.stats.delta_updates
            << " check_failures=" << test.stats.check_failures;
    io.send(summary.str());
    return test.failures == 0;
}

// Position parsing. Parse into a temporary board so malformed FENs or illegal
// move lists cannot leave the active game state partially modified.
static bool handle_position(const std::string &line, chess::Board &board, std::string &error)
{
    std::string rest = line.substr(std::string("position").size());
    rest = trim(rest);

    std::istringstream iss(rest);
    std::string token;
    if (!(iss >> token))
    {
        error = "missing startpos or fen";
        return false;
    }

    chess::Board candidate;

    if (token == "startpos")
    {
        candidate = chess::Board();
    }
    else if (token == "fen")
    {
        std::string f1, f2, f3, f4, f5, f6;
        if (!(iss >> f1 >> f2 >> f3 >> f4 >> f5 >> f6))
        {
            error = "FEN requires six fields";
            return false;
        }
        if (!valid_fen_board_layout(f1))
        {
            error = "invalid FEN board layout";
            return false;
        }
        if (!valid_fen_counter(f5, 0, 255) ||
            !valid_fen_counter(f6, 1, std::numeric_limits<int>::max() / 2))
        {
            error = "invalid FEN move counters";
            return false;
        }
        const std::string fen = f1 + " " + f2 + " " + f3 + " " + f4 + " " + f5 + " " + f6;
        if (!candidate.setFen(fen))
        {
            error = "invalid FEN";
            return false;
        }
        if (!validate_position_board(candidate, error))
            return false;
    }
    else
    {
        error = "expected startpos or fen";
        return false;
    }

    std::string token2;
    if (!(iss >> token2))
    {
        board = std::move(candidate);
        return true;
    }
    if (token2 != "moves")
    {
        error = "unexpected token after position: " + token2;
        return false;
    }

    std::string move_str;
    while (iss >> move_str)
    {
        chess::Move parsed = chess::Move::NO_MOVE;
        try
        {
            parsed = chess::uci::uciToMove(candidate, move_str);
        }
        catch (const std::exception &)
        {
            error = "invalid move notation: " + move_str;
            return false;
        }

        chess::Movelist legal_moves;
        chess::movegen::legalmoves(legal_moves, candidate);
        const auto legal = std::find(legal_moves.begin(), legal_moves.end(), parsed);
        if (parsed == chess::Move::NO_MOVE || legal == legal_moves.end())
        {
            error = "illegal move: " + move_str;
            return false;
        }
        candidate.makeMove(*legal);
    }

    board = std::move(candidate);
    return true;
}

static chess::Move pick_fallback_legal_move(const chess::Board &board)
{
    chess::Movelist ml;
    chess::movegen::legalmoves(ml, board);
    if (ml.empty())
        return chess::Move::NO_MOVE;
    return ml[0];
}

static chess::Move ensure_legal_or_fallback(const chess::Board &board, chess::Move candidate)
{
    chess::Movelist ml;
    chess::movegen::legalmoves(ml, board);
    if (ml.empty())
        return chess::Move::NO_MOVE;

    for (const auto &m : ml)
        if (m == candidate)
            return candidate;

    return ml[0];
}

// ----------------- Search worker -----------------

enum class StopReason : int
{
    None = 0,
    StopCmd = 1,
    PonderHit = 2,
    Internal = 3
};

struct SearchWorker
{
    std::atomic<bool> stop{false};
    std::atomic<int> stop_reason{static_cast<int>(StopReason::None)};
    std::atomic<bool> suppress_bestmove{false};
    std::thread th;

    // Protected state
    std::mutex state_m;
    bool running = false;
    bool pondering = false;

    // Stored for go ponder / ponderhit flow
    fast_engine::SearchLimits last_go_ponder_limits{};
    bool have_go_ponder_limits = false;

    void join_if_running()
    {
        if (th.joinable())
            th.join();
        stop.store(false, std::memory_order_relaxed);
        stop_reason.store(static_cast<int>(StopReason::None), std::memory_order_relaxed);
        suppress_bestmove.store(false, std::memory_order_relaxed);
        std::lock_guard<std::mutex> lk(state_m);
        running = false;
        pondering = false;
    }

    void request_stop()
    {
        stop.store(true, std::memory_order_relaxed);
    }
};

static fast_engine::SearchLimits parse_go_limits(const std::string &line)
{
    fast_engine::SearchLimits limits{};

    std::string rest = line.substr(std::string("go").size());
    rest = trim(rest);
    std::istringstream iss(rest);
    std::string token;

    while (iss >> token)
    {
        if (token == "depth")
        {
            int d;
            if (iss >> d)
                limits.depth = d;
        }
        else if (token == "movetime")
        {
            int ms;
            if (iss >> ms)
                limits.movetime_ms = ms;
        }
        else if (token == "wtime")
        {
            int ms;
            if (iss >> ms)
                limits.wtime_ms = ms;
        }
        else if (token == "btime")
        {
            int ms;
            if (iss >> ms)
                limits.btime_ms = ms;
        }
        else if (token == "winc")
        {
            int ms;
            if (iss >> ms)
                limits.winc_ms = ms;
        }
        else if (token == "binc")
        {
            int ms;
            if (iss >> ms)
                limits.binc_ms = ms;
        }
        else if (token == "movestogo")
        {
            int mtg;
            if (iss >> mtg)
                limits.movestogo = mtg;
        }
        else if (token == "nodes")
        {
            std::string value;
            if (iss >> value)
            {
                std::uint64_t nodes = 0;
                const auto parsed = std::from_chars(value.data(), value.data() + value.size(), nodes);
                if (parsed.ec == std::errc{} && parsed.ptr == value.data() + value.size())
                    limits.node_limit = nodes;
            }
        }
        else if (token == "infinite")
        {
            limits.infinite = true;
        }
        else if (token == "ponder")
        {
            limits.ponder = true;
        }
        // mate and searchmoves are not implemented yet.
    }

    return limits;
}

static void print_search_output(UciIO &io,
                                const SearchResult &result,
                                const chess::Move best,
                                const chess::Move ponder,
                                const bool include_ponder)
{
    const int depth_reached = result.depth_reached;
    const std::uint64_t nodes = result.nodes;

    const double t_sec = result.time_seconds;
    const std::uint64_t hits = result.tt_hits;
    const std::uint64_t misses = result.tt_misses;
    const std::uint64_t tt_total = hits + misses;

    const std::uint64_t nps = (t_sec > 0.0) ? static_cast<std::uint64_t>(nodes / t_sec) : 0ULL;

    const double tt_hit_rate = (tt_total > 0)
                                   ? (100.0 * static_cast<double>(hits) / static_cast<double>(tt_total))
                                   : 0.0;

    // Detailed stderr log
    {
        std::ostringstream dbg;
        dbg << std::fixed << std::setprecision(2);

        double branch = 0.0;
        if (depth_reached > 0 && nodes > 1)
        {
            branch = std::pow(static_cast<double>(nodes), 1.0 / static_cast<double>(depth_reached));
        }

        dbg << "[GO] depth=" << depth_reached
            << " score=" << result.score
            << " nodes=" << nodes
            << " time=" << t_sec << "s"
            << " nps=" << static_cast<double>(nps)
            << " branch=" << branch
            << " is_mate=" << (result.is_mate ? 1 : 0)
            << " is_draw=" << (result.is_draw ? 1 : 0)
            << " tt_hits=" << hits
            << " tt_misses=" << misses
            << " tt_hit_rate=" << std::setprecision(1) << tt_hit_rate << "%"
            << " q10=" << result.quiet_searched_ge10
            << " q10r=" << result.quiet_researched_ge10
            << " pvchg10=" << result.pv_firstmove_changes_ge10
            << " pvlast=" << result.pv_last_change_depth << "d";

        const double badcap_per_mn = (nodes > 0)
                                         ? (1e6 * static_cast<double>(result.badcap_searched) / static_cast<double>(nodes))
                                         : 0.0;

        const double badcapG_per_mn = (nodes > 0)
                                          ? (1e6 * static_cast<double>(result.badcap_generated) / static_cast<double>(nodes))
                                          : 0.0;
        const double lmg_avg = (result.legal_movegen_calls > 0)
                                   ? (static_cast<double>(result.legal_moves_generated) / static_cast<double>(result.legal_movegen_calls))
                                   : 0.0;

        dbg << " badcapN=" << result.badcap_nodes
            << " badcapP=" << result.badcap_picked
            << " badcapS=" << result.badcap_searched
            << " badcapS_Mn=" << std::setprecision(2) << badcap_per_mn
            << " badcapGN=" << result.badcap_gen_nodes
            << " badcapG=" << result.badcap_generated
            << " badcapG_Mn=" << std::setprecision(2) << badcapG_per_mn
            << " lmgC=" << result.legal_movegen_calls
            << " lmgM=" << result.legal_moves_generated
            << " lmgAvg=" << std::setprecision(2) << lmg_avg
            << " razorAttempts=" << result.razor_attempts
            << " razorCutoffs=" << result.razor_cutoffs
            << " probcutNodes=" << result.probcut_nodes
            << " probcutCandidates=" << result.probcut_candidates
            << " probcutSeeRejects=" << result.probcut_see_rejects
            << " probcutQsPasses=" << result.probcut_qs_passes
            << " probcutSearches=" << result.probcut_searches
            << " probcutCutoffs=" << result.probcut_cutoffs
            << " aspRtot=" << result.aspiration_retries_total
            << " aspFLtot=" << result.aspiration_fail_lows_total
            << " aspFHtot=" << result.aspiration_fail_highs_total
            << " aspR=" << result.final_aspiration_retries
            << " aspFL=" << result.final_aspiration_fail_lows
            << " aspFH=" << result.final_aspiration_fail_highs
            << " jump=" << result.final_score_jump
            << " gap=" << result.final_bestmove_gap
            << " share=" << std::setprecision(3) << result.final_bestmove_subtree_share
            << " ttq=" << static_cast<int>(result.final_root_tt_quality)
            << " nnAccRefresh=" << result.neural_accumulator.refreshes
            << " nnAccInvalid=" << result.neural_accumulator.invalid_fallbacks
            << " nnAccDelta=" << result.neural_accumulator.delta_updates
            << " nnAccCheckFail=" << result.neural_accumulator.check_failures;

        io.log(dbg.str());
    }

    std::ostringstream bm;
    bm << "bestmove " << chess::uci::moveToUci(best);
    if (include_ponder && ponder != chess::Move::NO_MOVE)
    {
        bm << " ponder " << chess::uci::moveToUci(ponder);
    }
    io.send(bm.str());
}

static void start_search_async(SearchWorker &w,
                               UciIO &io,
                               Engine &engine,
                               const EngineConfig &config,
                               const chess::Board &board,
                               const fast_engine::SearchLimits &limits,
                               bool pondering_mode)
{
    // Stop any current search before replacing worker state.
    if (w.th.joinable())
    {
        w.stop_reason.store(static_cast<int>(StopReason::Internal), std::memory_order_relaxed);
        w.suppress_bestmove.store(true, std::memory_order_relaxed);
        w.request_stop();
        w.th.join();
    }
    w.stop.store(false, std::memory_order_relaxed);
    w.stop_reason.store(static_cast<int>(StopReason::None), std::memory_order_relaxed);
    w.suppress_bestmove.store(false, std::memory_order_relaxed);

    {
        std::lock_guard<std::mutex> lk(w.state_m);
        w.running = true;
        w.pondering = pondering_mode;
        if (pondering_mode)
        {
            w.last_go_ponder_limits = limits;
            w.have_go_ponder_limits = true;
        }
    }

    // Per UCI, the preceding "position" command already includes the expected
    // opponent move. Ponder exactly that supplied position; never guess or apply
    // an additional move here.
    chess::Board search_board = board;

    // Log time management summary at go time.
    const auto stm = search_board.sideToMove();
    const fast_engine::TimeBudget tb = (limits.ponder || limits.infinite)
                                           ? fast_engine::TimeBudget{}
                                           : fast_engine::compute_time_budget(limits, stm, config);
    {
        std::ostringstream tm;
        tm << "[TM] stm=" << (stm == chess::Color::WHITE ? 'w' : 'b')
           << " depth=" << (limits.depth > 0 ? limits.depth : config.search_depth)
           << " wtime=" << limits.wtime_ms
           << " btime=" << limits.btime_ms
           << " winc=" << limits.winc_ms
           << " binc=" << limits.binc_ms
           << " movestogo=" << limits.movestogo
           << " movetime=" << limits.movetime_ms
           << " nodes=" << limits.node_limit
           << " soft=" << (tb.enabled ? tb.soft_ms : 0)
           << " hard=" << (tb.enabled ? tb.hard_ms : 0)
           << " overhead=" << tb.overhead_ms
           << " maxDepthTimed=" << config.max_depth_timed
           << " ponderOpt=" << (config.ponder ? 1 : 0)
           << " goPonder=" << (limits.ponder ? 1 : 0)
           << " infinite=" << (limits.infinite ? 1 : 0);
        io.log(tm.str());
    }

    w.th = std::thread([&w, &io, &engine, config, search_board, limits, pondering_mode]() mutable
                       {
        SearchResult result{};

        // Many GUIs do not expect heavy "info" traffic during ponder and can misbehave
        // (or even stop reading stdout) when a game ends on time. Keep ponder output quiet.
        IterationCallback on_iter = [&io](const IterationInfo &ii) {
            print_iteration_info(io, ii);
        };

        const bool ok = engine.search_position(const_cast<chess::Board &>(search_board),
                                               limits,
                                               result,
                                               &w.stop,
                                               on_iter);

        // If we were pondering, we generally do not output bestmove.
        // However, UCI requires a bestmove reply after a "stop" command even in ponder mode.
        if (pondering_mode)
        {
            const int reason = w.stop_reason.load(std::memory_order_relaxed);
            const bool suppress = w.suppress_bestmove.load(std::memory_order_relaxed);
            if (reason == static_cast<int>(StopReason::StopCmd) && !suppress)
            {
                chess::Move best = (ok && result.has_best_move)
                    ? ensure_legal_or_fallback(search_board, result.best_move)
                    : pick_fallback_legal_move(search_board);

                if (best == chess::Move::NO_MOVE)
                {
                    io.send("bestmove 0000");
                    return;
                }

                std::ostringstream bm;
                bm << "bestmove " << chess::uci::moveToUci(best);
                io.send(bm.str());
            }
            return;
        }

        // Internal stops (reconfig / new position) should not emit spurious bestmove.
        if (w.suppress_bestmove.load(std::memory_order_relaxed))
            return;

        chess::Move best = (ok && result.has_best_move)
            ? ensure_legal_or_fallback(search_board, result.best_move)
            : pick_fallback_legal_move(search_board);

        if (best == chess::Move::NO_MOVE)
        {
            io.send("bestmove 0000");
            return;
        }

        chess::Move ponder = chess::Move::NO_MOVE;
        if (config.ponder && result.has_ponder_move)
            ponder = result.ponder_move;

        print_search_output(io, result, best, ponder, config.ponder); });
}

static void handle_stop(SearchWorker &w, StopReason reason, bool suppress_output)
{
    if (w.th.joinable())
    {
        w.stop_reason.store(static_cast<int>(reason), std::memory_order_relaxed);
        w.suppress_bestmove.store(suppress_output, std::memory_order_relaxed);
        w.request_stop();
        w.th.join();
    }
    w.stop.store(false, std::memory_order_relaxed);
    w.stop_reason.store(static_cast<int>(StopReason::None), std::memory_order_relaxed);
    w.suppress_bestmove.store(false, std::memory_order_relaxed);
    {
        std::lock_guard<std::mutex> lk(w.state_m);
        w.running = false;
        w.pondering = false;
    }
}

static void handle_ponderhit(SearchWorker &w,
                             UciIO &io,
                             Engine &engine,
                             const EngineConfig &config,
                             const chess::Board &board)
{
    // Only meaningful if we are currently pondering.
    bool was_pondering = false;
    fast_engine::SearchLimits saved_limits{};

    {
        std::lock_guard<std::mutex> lk(w.state_m);
        was_pondering = w.pondering && w.th.joinable() && w.have_go_ponder_limits;
        if (was_pondering)
            saved_limits = w.last_go_ponder_limits;
    }

    if (!was_pondering)
        return;
    // Stop the current ponder search (no output).
    handle_stop(w, StopReason::PonderHit, /*suppress_output=*/true);

    // Convert to a normal timed search using the same limits.
    saved_limits.ponder = false;
    saved_limits.infinite = false;

    {
        std::lock_guard<std::mutex> lk(w.state_m);
        w.pondering = false;
        w.running = true;
    }

    // Start a normal search that will output bestmove.
    start_search_async(w,
                       io,
                       engine,
                       config,
                       board,
                       saved_limits,
                       /*pondering_mode=*/false);
}

int main()
{
    UciIO io;

    EngineConfig config;
    std::unique_ptr<Engine> engine;
    chess::Board board; // startpos
    // Note: ordering heuristics (history/continuation/capture history) should persist within a game.
    // They are reset only on the UCI "ucinewgame" command.

    SearchWorker worker;

    std::string line;
    while (std::getline(std::cin, line))
    {
        line = trim(line);
        if (line.empty())
            continue;

        if (line == "uci")
        {
            auto to_cp = [](double x) -> int
            {
                return static_cast<int>(std::lround(x * 100.0));
            };
            auto as_bool = [](bool b)
            {
                return b ? "true" : "false";
            };

            io.send(std::string("id name ") + fast_engine::ENGINE_NAME + " " + fast_engine::ENGINE_VERSION);
            io.send("id author Daniel Collins");

            io.send("option name SearchDepth type spin default " + std::to_string(config.search_depth) + " min 1 max 20");
            io.send("option name MaxDepthTimed type spin default " + std::to_string(config.max_depth_timed) + " min 1 max 128");
            io.send("option name MoveOverhead type spin default " + std::to_string(config.move_overhead_ms) + " min 0 max 2000");
            io.send("option name Ponder type check default " + std::string(as_bool(config.ponder)));

            io.send("option name EvalBackend type combo default " + std::string(eval_backend_uci_name(config.eval_backend)) + " var hce var neural_dummy var neural_simple var neural_accum var neural_quant var neural_quant_accum var neural_halfkp var neural_halfkp_quant var neural_halfkp_quant_accum");
            io.send("option name NeuralModelPath type string default " + config.neural_model_path);
            io.send("option name NeuralEndgameFallback type check default " + std::string(as_bool(config.neural_endgame_fallback)));
            io.send("option name NeuralEndgameMaterialLimit type spin default " + std::to_string(config.neural_endgame_material_limit) + " min 0 max 40");
            io.send("option name NeuralPawnOnlyFallback type check default " + std::string(as_bool(config.neural_pawn_only_fallback)));
            io.send("option name NeuralAccumulatorCheck type check default " + std::string(as_bool(config.neural_accumulator_check)));
            io.send("option name SyzygyPath type string default " + config.syzygy_path);
            io.send("option name SyzygyProbeLimit type spin default " + std::to_string(config.syzygy_probe_limit) + " min 0 max 7");
            io.send("option name SyzygyRootProbe type check default " + std::string(as_bool(config.syzygy_root_probe)));

            // Evaluation scales are exposed as x100 integer multipliers.
            io.send("option name MaterialScale type spin default " + std::to_string(to_cp(config.eval.material)) + " min 0 max 300");
            io.send("option name ImbalanceScale type spin default " + std::to_string(to_cp(config.eval.imbalance)) + " min 0 max 300");

            io.send("option name KingCrowdingScale type spin default " + std::to_string(to_cp(config.eval.king_crowding)) + " min 0 max 300");
            io.send("option name MobilityScale type spin default " + std::to_string(to_cp(config.eval.mobility)) + " min 0 max 300");
            io.send("option name XRayScale type spin default " + std::to_string(to_cp(config.eval.xray_pins)) + " min 0 max 300");

            io.send("option name SpaceScale type spin default " + std::to_string(to_cp(config.eval.space)) + " min 0 max 300");
            io.send("option name OutpostScale type spin default " + std::to_string(to_cp(config.eval.outposts)) + " min 0 max 300");
            io.send("option name ClosednessScale type spin default " + std::to_string(to_cp(config.eval.closedness)) + " min 0 max 300");

            io.send("option name PawnStructureScale type spin default " + std::to_string(to_cp(config.eval.pawn_structure)) + " min 0 max 300");
            io.send("option name PassedPawnScale type spin default " + std::to_string(to_cp(config.eval.passed_pawns)) + " min 0 max 300");
            io.send("option name ComplexityScale type spin default " + std::to_string(to_cp(config.eval.complexity)) + " min 0 max 300");

            io.send("option name RookActivityScale type spin default " + std::to_string(to_cp(config.eval.rook_activity)) + " min 0 max 300");
            io.send("option name KingSafetyScale type spin default " + std::to_string(to_cp(config.eval.king_safety)) + " min 0 max 300");
            io.send("option name BishopPairScale type spin default " + std::to_string(to_cp(config.eval.bishop_pair_bad_bishop)) + " min 0 max 300");

            io.send("option name PSTScale type spin default " + std::to_string(to_cp(config.eval.pst)) + " min 0 max 300");
            io.send("option name UseStockPST type check default " + std::string(as_bool(config.eval.use_stock_pst)));

            io.send("option name ThreatTerm type spin default " + std::to_string(to_cp(config.eval.threats)) + " min 0 max 300");
            io.send("option name QueenVulnerabilityScale type spin default " + std::to_string(to_cp(config.eval.queen_vulnerability)) + " min 0 max 300");

            io.send("option name TempoBonus type spin default " + std::to_string(config.tempo_bonus_cp) + " min 0 max 50");
            io.send("option name EnableEndgameScaling type check default " + std::string(as_bool(config.enable_endgame_scaling)));

            io.send("option name Hash type spin default " + std::to_string(std::lround(config.hash_mb)) + " min 1 max 4096");
            io.send("option name UseQuiescence type check default " + std::string(as_bool(config.use_quiescence)));
            io.send("option name UseRazoring type check default " + std::string(as_bool(config.use_razoring)));
            io.send("option name RazorMarginD2 type spin default " + std::to_string(config.razor_margin_d2) + " min 0 max 3000");
            io.send("option name RazorMarginD3 type spin default " + std::to_string(config.razor_margin_d3) + " min 0 max 5000");

            // Search feature toggles.
            io.send("option name UseHistoryHeuristic type check default " + std::string(as_bool(config.use_history_heuristic)));
            io.send("option name UseCaptureHistory type check default " + std::string(as_bool(config.use_capture_history)));
            io.send("option name UseContinuationHistory type check default " + std::string(as_bool(config.use_continuation_history)));
            io.send("option name UseProbCut type check default " + std::string(as_bool(config.use_probcut)));
            io.send("option name GoodCaptureSEEThreshold type spin default " + std::to_string(config.good_capture_see_threshold_cp) + " min -100 max 100");
            io.send("option name BadCapturePenalty type spin default " + std::to_string(config.bad_capture_penalty_cp) + " min 0 max 250");
            io.send("option name HistoryBonusMult type spin default " + std::to_string(static_cast<int>(std::llround(config.history_ordering_mult * 100.0))) + " min 0 max 300");
            io.send("option name ContinuationBonusMult type spin default " + std::to_string(static_cast<int>(std::llround(config.continuation_ordering_mult * 100.0))) + " min 0 max 300");
            io.send("option name HistoryCutoffBonus type spin default " + std::to_string(static_cast<int>(std::llround(config.history_cutoff_bonus_mult * 100.0))) + " min 0 max 300");
            io.send("option name HistoryNegUpdate type spin default " + std::to_string(static_cast<int>(std::llround(config.history_neg_update_mult * 100.0))) + " min 0 max 300");
            io.send("option name ContCutoffBonus type spin default " + std::to_string(static_cast<int>(std::llround(config.cont_cutoff_bonus_mult * 100.0))) + " min 0 max 300");
            io.send("option name ContNegUpdate type spin default " + std::to_string(static_cast<int>(std::llround(config.cont_neg_update_mult * 100.0))) + " min 0 max 300");
            io.send("option name LMRHistoryRelief type spin default " + std::to_string(static_cast<int>(std::llround(config.lmr_history_relief_mult * 100.0))) + " min 0 max 300");
            io.send("option name LMRHistoryPenalty type spin default " + std::to_string(static_cast<int>(std::llround(config.lmr_history_penalty_mult * 100.0))) + " min 0 max 300");
            io.send("option name LMRBase type spin default " + std::to_string(static_cast<int>(std::llround(config.lmr_base_mult * 100.0))) + " min 0 max 300");
            io.send("option name LMRSlope type spin default " + std::to_string(static_cast<int>(std::llround(config.lmr_slope_mult * 100.0))) + " min 0 max 300");
            io.send("option name CaptureHistoryMult type spin default " + std::to_string(config.capture_history_ordering_mult) + " min 0 max 3");
            io.send("option name UseNullMovePruning type check default " + std::string(as_bool(config.use_null_move_pruning)));
            io.send("option name UseMoveCountPruning type check default " + std::string(as_bool(config.use_move_count_pruning)));
            io.send("option name UseCorrectionHistory type check default " + std::string(as_bool(config.use_correction_history)));
            io.send("option name CorrectionHistoryScale type spin default " + std::to_string(static_cast<int>(std::lround(config.correction_history_scale * 100.0))) + " min 0 max 200");

            io.send("uciok");
        }
        else if (line == "isready")
        {
            (void)neural_backend_ready(config, io);
            if (config.syzygy_root_probe && !config.syzygy_path.empty() &&
                !fast_engine::initialize_syzygy(config))
            {
                io.send("info string SyzygyPath load failed " + config.syzygy_path);
            }
            io.send("readyok");
        }
        else if (is_uci_command(line, "setoption"))
        {
            // If a search is running, stop it first to avoid reconfiguring mid-search.
            handle_stop(worker, StopReason::Internal, /*suppress_output=*/true);
            try
            {
                handle_setoption(line, config, engine, io);
            }
            catch (const std::exception &e)
            {
                io.send("info string setoption rejected: " + std::string(e.what()));
            }
        }
        else if (line == "ucinewgame")
        {
            handle_stop(worker, StopReason::Internal, /*suppress_output=*/true);
            board = chess::Board();

            // Per UCI spec, ucinewgame is emitted once for a new game. Reset stateful
            // move-ordering heuristics and clear the TT here (and only here).
            fast_engine::reset_search_heuristics();
            if (engine)
                engine->clearTT();

            // Clear evaluation caches to keep per-game behavior stable.
            fast_engine::clear_eval_cache();
        }
        else if (is_uci_command(line, "position"))
        {
            // Position updates typically arrive when not searching; stop if needed.
            handle_stop(worker, StopReason::Internal, /*suppress_output=*/true);
            std::string error;
            if (!handle_position(line, board, error))
                io.send("info string position rejected: " + error);
        }
        else if (line == "nnaccumtest")
        {
            handle_stop(worker, StopReason::Internal, /*suppress_output=*/true);
            (void)run_neural_accumulator_selftest(config, io);
        }
        else if (is_uci_command(line, "go"))
        {
            if (!neural_backend_ready(config, io))
            {
                io.send("bestmove 0000");
                continue;
            }

            if (!engine)
                engine = std::make_unique<Engine>(config);

            fast_engine::SearchLimits limits = parse_go_limits(line);

            // Robustness: some GUIs can still send "go ponder" even when the engine's
            // Ponder option is disabled. Treat that as a normal timed search; otherwise
            // we'd enter an effectively-infinite search and never reply.
            if (limits.ponder && !config.ponder)
            {
                limits.ponder = false;
            }

            // In ponder mode, search the position supplied by the GUI until stop/ponderhit.
            if (limits.ponder && config.ponder)
            {
                start_search_async(worker,
                                   io,
                                   *engine,
                                   config,
                                   board,
                                   limits,
                                   /*pondering_mode=*/true);
            }
            else
            {
                start_search_async(worker,
                                   io,
                                   *engine,
                                   config,
                                   board,
                                   limits,
                                   /*pondering_mode=*/false);
            }
        }
        else if (line == "stop")
        {
            // Stop current search; per UCI, a bestmove reply is required even in ponder mode.
            handle_stop(worker, StopReason::StopCmd, /*suppress_output=*/false);
        }
        else if (line == "ponderhit")
        {
            if (engine)
                handle_ponderhit(worker, io, *engine, config, board);
        }
        else if (line == "quit")
        {
            handle_stop(worker, StopReason::Internal, /*suppress_output=*/true);
            break;
        }
    }

    handle_stop(worker, StopReason::Internal, /*suppress_output=*/true);
    return 0;
}
