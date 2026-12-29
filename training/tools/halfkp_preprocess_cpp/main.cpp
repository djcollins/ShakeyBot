#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cctype>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <mutex>
#include <optional>
#include <queue>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

namespace fs = std::filesystem;

namespace {

constexpr int FeatureCount = 64 * 64 * 5 * 2;
constexpr int MaxActive = 30;
constexpr int PerspectiveCount = 2;
constexpr int WhitePerspective = 0;
constexpr int BlackPerspective = 1;

struct Options {
    std::vector<std::string> inputs;
    fs::path output_dir = "training/shards";
    double clip_cp = 1200.0;
    bool augment_color_flip = false;
    bool augment_horizontal_flip = false;
    int workers = std::max(1u, std::thread::hardware_concurrency());
    int validation_permille = 50;
    int shard_rows = 200000;
    std::int64_t max_rows = 0;
    int chunk_rows = 100000;
    std::string compression = "none";
};

struct RawRow {
    std::string line;
    // A chunk can span files. The immutable input list outlives all workers.
    const fs::path& file;
    std::uint64_t line_number;
};

struct Chunk {
    int id = 0;
    std::vector<RawRow> rows;
};

struct Encoded {
    std::array<std::uint16_t, PerspectiveCount * MaxActive> indices{};
    std::array<std::uint8_t, PerspectiveCount * MaxActive> mask{};
    std::int8_t stm = 0;
    int white_active = 0;
    int black_active = 0;
};

struct Piece {
    int color = 0;
    int type = 0;
    int square = 0;
};

struct Stats {
    std::uint64_t source_rows = 0;
    std::uint64_t rows = 0;
    std::uint64_t augmented_rows = 0;
    std::uint64_t train_rows = 0;
    std::uint64_t val_rows = 0;
    std::uint64_t clipped_rows = 0;
    std::uint64_t horizontal_flip_eligible_source_rows = 0;
    std::uint64_t horizontal_flip_skipped_castling_rows = 0;
    std::uint64_t horizontal_augmented_rows = 0;
    std::uint64_t color_horizontal_augmented_rows = 0;
    std::optional<double> raw_min;
    std::optional<double> raw_max;
    std::map<std::string, std::uint64_t> side_to_move;
    std::map<std::string, std::uint64_t> active_counts;
};

std::uint32_t crc32_table[256];

void init_crc32_table() {
    for (std::uint32_t i = 0; i < 256; ++i) {
        std::uint32_t c = i;
        for (int j = 0; j < 8; ++j) {
            c = (c & 1u) ? (0xedb88320u ^ (c >> 1u)) : (c >> 1u);
        }
        crc32_table[i] = c;
    }
}

std::uint32_t crc32_bytes(const std::uint8_t* data, std::size_t size) {
    std::uint32_t c = 0xffffffffu;
    for (std::size_t i = 0; i < size; ++i) {
        c = crc32_table[(c ^ data[i]) & 0xffu] ^ (c >> 8u);
    }
    return c ^ 0xffffffffu;
}

void write_u16(std::ostream& out, std::uint16_t value) {
    out.put(static_cast<char>(value & 0xffu));
    out.put(static_cast<char>((value >> 8u) & 0xffu));
}

void write_u32(std::ostream& out, std::uint32_t value) {
    out.put(static_cast<char>(value & 0xffu));
    out.put(static_cast<char>((value >> 8u) & 0xffu));
    out.put(static_cast<char>((value >> 16u) & 0xffu));
    out.put(static_cast<char>((value >> 24u) & 0xffu));
}

template <typename T>
void append_le(std::vector<std::uint8_t>& out, T value) {
    static_assert(std::is_integral_v<T>);
    using U = std::make_unsigned_t<T>;
    U v = static_cast<U>(value);
    for (std::size_t i = 0; i < sizeof(T); ++i) {
        out.push_back(static_cast<std::uint8_t>((v >> (8u * i)) & 0xffu));
    }
}

void append_f32_le(std::vector<std::uint8_t>& out, float value) {
    static_assert(sizeof(float) == sizeof(std::uint32_t));
    std::uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(float));
    append_le<std::uint32_t>(out, bits);
}

std::vector<std::string> split_ws(const std::string& text) {
    std::istringstream in(text);
    std::vector<std::string> parts;
    std::string part;
    while (in >> part) {
        parts.push_back(part);
    }
    return parts;
}

std::string join_ws(const std::vector<std::string>& parts) {
    std::string out;
    for (std::size_t i = 0; i < parts.size(); ++i) {
        if (i) out.push_back(' ');
        out += parts[i];
    }
    return out;
}

int piece_color(char ch) {
    if (ch >= 'A' && ch <= 'Z') return 0;
    if (ch >= 'a' && ch <= 'z') return 1;
    return -1;
}

int piece_type(char ch) {
    switch (ch) {
        case 'P': case 'p': return 0;
        case 'N': case 'n': return 1;
        case 'B': case 'b': return 2;
        case 'R': case 'r': return 3;
        case 'Q': case 'q': return 4;
        case 'K': case 'k': return 5;
        default: return -1;
    }
}

char flip_piece_color(char ch) {
    switch (ch) {
        case 'P': return 'p';
        case 'N': return 'n';
        case 'B': return 'b';
        case 'R': return 'r';
        case 'Q': return 'q';
        case 'K': return 'k';
        case 'p': return 'P';
        case 'n': return 'N';
        case 'b': return 'B';
        case 'r': return 'R';
        case 'q': return 'Q';
        case 'k': return 'K';
        default: return ch;
    }
}

std::vector<std::string> split_ranks(const std::string& placement) {
    std::vector<std::string> ranks;
    std::string cur;
    for (char ch : placement) {
        if (ch == '/') {
            ranks.push_back(cur);
            cur.clear();
        } else {
            cur.push_back(ch);
        }
    }
    ranks.push_back(cur);
    if (ranks.size() != 8) {
        throw std::runtime_error("invalid FEN placement rank count: " + placement);
    }
    return ranks;
}

void validate_rank_width(const std::string& rank, const std::string& placement) {
    int width = 0;
    for (char ch : rank) {
        if (ch >= '1' && ch <= '8') {
            width += ch - '0';
        } else if (piece_type(ch) >= 0) {
            width += 1;
        } else {
            throw std::runtime_error("invalid FEN rank in placement: " + placement);
        }
    }
    if (width != 8) {
        throw std::runtime_error("invalid FEN rank width in placement: " + placement);
    }
}

int square_of(int file, int rank) {
    return rank * 8 + file;
}

std::array<char, 64> expand_board(const std::string& placement) {
    auto ranks = split_ranks(placement);
    std::array<char, 64> board{};
    board.fill('.');
    for (int fen_rank = 0; fen_rank < 8; ++fen_rank) {
        int file = 0;
        bool previous_digit = false;
        for (char ch : ranks[static_cast<std::size_t>(fen_rank)]) {
            if (ch >= '1' && ch <= '8') {
                if (previous_digit) throw std::runtime_error("FEN rank uses adjacent digit runs");
                file += ch - '0';
                previous_digit = true;
            } else if (piece_type(ch) >= 0) {
                if (file >= 8) throw std::runtime_error("FEN rank is wider than eight files");
                board[static_cast<std::size_t>(square_of(file, 7 - fen_rank))] = ch;
                ++file;
                previous_digit = false;
            } else {
                throw std::runtime_error("invalid FEN placement character");
            }
            if (file > 8) throw std::runtime_error("FEN rank is wider than eight files");
        }
        if (file != 8) throw std::runtime_error("FEN rank is not eight files wide");
    }
    return board;
}

bool attacked(const std::array<char, 64>& board, int target, bool by_white) {
    const int file = target & 7;
    const int rank = target >> 3;
    const char pawn = by_white ? 'P' : 'p';
    const int pawn_rank = by_white ? rank - 1 : rank + 1;
    if (pawn_rank >= 0 && pawn_rank < 8) {
        for (int pawn_file : {file - 1, file + 1}) {
            if (pawn_file >= 0 && pawn_file < 8 && board[static_cast<std::size_t>(square_of(pawn_file, pawn_rank))] == pawn) {
                return true;
            }
        }
    }

    const char knight = by_white ? 'N' : 'n';
    constexpr std::array<std::pair<int, int>, 8> knight_steps{{
        {1, 2}, {2, 1}, {2, -1}, {1, -2}, {-1, -2}, {-2, -1}, {-2, 1}, {-1, 2},
    }};
    for (auto [df, dr] : knight_steps) {
        int f = file + df, r = rank + dr;
        if (f >= 0 && f < 8 && r >= 0 && r < 8 && board[static_cast<std::size_t>(square_of(f, r))] == knight) return true;
    }

    const char king = by_white ? 'K' : 'k';
    for (int df = -1; df <= 1; ++df) {
        for (int dr = -1; dr <= 1; ++dr) {
            if (df == 0 && dr == 0) continue;
            int f = file + df, r = rank + dr;
            if (f >= 0 && f < 8 && r >= 0 && r < 8 && board[static_cast<std::size_t>(square_of(f, r))] == king) return true;
        }
    }

    const char bishop = by_white ? 'B' : 'b';
    const char rook = by_white ? 'R' : 'r';
    const char queen = by_white ? 'Q' : 'q';
    constexpr std::array<std::pair<int, int>, 8> ray_steps{{
        {1, 1}, {1, -1}, {-1, 1}, {-1, -1}, {1, 0}, {-1, 0}, {0, 1}, {0, -1},
    }};
    for (std::size_t direction = 0; direction < ray_steps.size(); ++direction) {
        auto [df, dr] = ray_steps[direction];
        int f = file + df, r = rank + dr;
        while (f >= 0 && f < 8 && r >= 0 && r < 8) {
            char piece = board[static_cast<std::size_t>(square_of(f, r))];
            if (piece != '.') {
                if (piece == queen || (direction < 4 ? piece == bishop : piece == rook)) return true;
                break;
            }
            f += df;
            r += dr;
        }
    }
    return false;
}

long long parse_integer_field(const std::string& value, const std::string& name) {
    std::size_t consumed = 0;
    long long parsed = 0;
    try {
        parsed = std::stoll(value, &consumed);
    } catch (const std::exception&) {
        throw std::runtime_error("FEN " + name + " must be an integer");
    }
    if (consumed != value.size()) throw std::runtime_error("FEN " + name + " must be an integer");
    return parsed;
}

void validate_training_example(const std::string& fen, double raw_pawns) {
    if (!std::isfinite(raw_pawns)) throw std::runtime_error("label must be finite");
    auto parts = split_ws(fen);
    if (parts.size() != 6) throw std::runtime_error("training FEN must contain exactly six fields");
    const auto board = expand_board(parts[0]);
    const std::string& stm = parts[1];
    const std::string& castling = parts[2];
    const std::string& ep = parts[3];
    if (stm != "w" && stm != "b") throw std::runtime_error("FEN side to move must be w or b");

    if (castling != "-") {
        const std::string order = "KQkq";
        std::size_t previous = 0;
        bool first = true;
        std::array<bool, 4> seen{};
        for (char right : castling) {
            std::size_t index = order.find(right);
            if (index == std::string::npos || seen[index] || (!first && index <= previous)) {
                throw std::runtime_error("invalid, duplicate, or unordered FEN castling rights");
            }
            seen[index] = true;
            previous = index;
            first = false;
        }
    }
    if (parse_integer_field(parts[4], "halfmove counter") < 0 || parse_integer_field(parts[5], "fullmove counter") < 1) {
        throw std::runtime_error("invalid FEN move counters");
    }

    auto count = [&](char piece) { return static_cast<int>(std::count(board.begin(), board.end(), piece)); };
    if (count('K') != 1 || count('k') != 1) throw std::runtime_error("FEN must contain exactly one king per side");
    for (bool white : {true, false}) {
        const char pawn = white ? 'P' : 'p';
        const char knight = white ? 'N' : 'n';
        const char bishop = white ? 'B' : 'b';
        const char rook = white ? 'R' : 'r';
        const char queen = white ? 'Q' : 'q';
        const char king = white ? 'K' : 'k';
        const int pawns = count(pawn);
        const int total = pawns + count(knight) + count(bishop) + count(rook) + count(queen) + count(king);
        if (pawns > 8 || total > 16) throw std::runtime_error("impossible piece count");
        const int promotions = std::max(0, count(knight) - 2) + std::max(0, count(bishop) - 2)
            + std::max(0, count(rook) - 2) + std::max(0, count(queen) - 1);
        if (promotions > 8 - pawns) throw std::runtime_error("impossible promoted material");
    }
    for (int file = 0; file < 8; ++file) {
        if (board[static_cast<std::size_t>(square_of(file, 0))] == 'P' ||
            board[static_cast<std::size_t>(square_of(file, 0))] == 'p' ||
            board[static_cast<std::size_t>(square_of(file, 7))] == 'P' ||
            board[static_cast<std::size_t>(square_of(file, 7))] == 'p') {
            throw std::runtime_error("pawns may not occupy the first or eighth rank");
        }
    }

    const int white_king = static_cast<int>(std::find(board.begin(), board.end(), 'K') - board.begin());
    const int black_king = static_cast<int>(std::find(board.begin(), board.end(), 'k') - board.begin());
    if (std::max(std::abs((white_king & 7) - (black_king & 7)), std::abs((white_king >> 3) - (black_king >> 3))) <= 1) {
        throw std::runtime_error("kings may not be adjacent");
    }
    const bool white_in_check = attacked(board, white_king, false);
    const bool black_in_check = attacked(board, black_king, true);
    if (white_in_check && black_in_check) throw std::runtime_error("both kings may not be in check");
    if ((stm == "w" && black_in_check) || (stm == "b" && white_in_check)) {
        throw std::runtime_error("the side not to move may not be in check");
    }

    for (char right : castling == "-" ? std::string{} : castling) {
        bool valid = (right == 'K' && board[4] == 'K' && board[7] == 'R')
            || (right == 'Q' && board[4] == 'K' && board[0] == 'R')
            || (right == 'k' && board[60] == 'k' && board[63] == 'r')
            || (right == 'q' && board[60] == 'k' && board[56] == 'r');
        if (!valid) throw std::runtime_error("castling rights do not match king and rook placement");
    }

    if (ep != "-") {
        if (ep.size() != 2 || ep[0] < 'a' || ep[0] > 'h' || (ep[1] != '3' && ep[1] != '6')) {
            throw std::runtime_error("invalid FEN en-passant square");
        }
        if ((stm == "w" && ep[1] != '6') || (stm == "b" && ep[1] != '3')) {
            throw std::runtime_error("en-passant rank disagrees with side to move");
        }
        const int ep_square = square_of(ep[0] - 'a', ep[1] - '1');
        if (board[static_cast<std::size_t>(ep_square)] != '.') throw std::runtime_error("en-passant target square must be empty");
        const int pawn_square = stm == "w" ? ep_square - 8 : ep_square + 8;
        const char pawn = stm == "w" ? 'p' : 'P';
        if (pawn_square < 0 || pawn_square >= 64 || board[static_cast<std::size_t>(pawn_square)] != pawn) {
            throw std::runtime_error("en-passant square has no matching double-moved pawn");
        }
    }
}

std::string color_flip_placement_vertical(const std::string& placement) {
    auto ranks = split_ranks(placement);
    std::string out;
    for (int i = 7; i >= 0; --i) {
        if (!out.empty()) out.push_back('/');
        validate_rank_width(ranks[static_cast<std::size_t>(i)], placement);
        for (char ch : ranks[static_cast<std::size_t>(i)]) {
            out.push_back(flip_piece_color(ch));
        }
    }
    return out;
}

std::string horizontal_flip_placement(const std::string& placement) {
    auto ranks = split_ranks(placement);
    std::string out;
    for (std::size_t i = 0; i < ranks.size(); ++i) {
        validate_rank_width(ranks[i], placement);
        if (i) out.push_back('/');
        out.append(ranks[i].rbegin(), ranks[i].rend());
    }
    return out;
}

std::string flip_castling_color(const std::string& castling) {
    if (castling == "-") return "-";
    bool k = false, q = false, bk = false, bq = false;
    for (char ch : castling) {
        if (ch == 'K') bk = true;
        if (ch == 'Q') bq = true;
        if (ch == 'k') k = true;
        if (ch == 'q') q = true;
    }
    std::string out;
    if (k) out.push_back('K');
    if (q) out.push_back('Q');
    if (bk) out.push_back('k');
    if (bq) out.push_back('q');
    return out.empty() ? "-" : out;
}

std::string flip_ep_vertical(const std::string& square) {
    if (square == "-") return "-";
    if (square.size() != 2 || square[0] < 'a' || square[0] > 'h' || square[1] < '1' || square[1] > '8') {
        throw std::runtime_error("invalid en-passant square: " + square);
    }
    std::string out = square;
    out[1] = static_cast<char>('0' + (9 - (square[1] - '0')));
    return out;
}

std::string flip_ep_horizontal(const std::string& square) {
    if (square == "-") return "-";
    if (square.size() != 2 || square[0] < 'a' || square[0] > 'h' || square[1] < '1' || square[1] > '8') {
        throw std::runtime_error("invalid en-passant square: " + square);
    }
    std::string out = square;
    out[0] = static_cast<char>('h' - (square[0] - 'a'));
    return out;
}

bool has_castling_rights(const std::string& fen) {
    auto parts = split_ws(fen);
    return parts.size() > 2 && parts[2] != "-";
}

std::string color_flip_fen_vertical(const std::string& fen) {
    auto parts = split_ws(fen);
    if (parts.size() < 2) throw std::runtime_error("invalid FEN: " + fen);
    parts[0] = color_flip_placement_vertical(parts[0]);
    if (parts[1] == "w") {
        parts[1] = "b";
    } else if (parts[1] == "b") {
        parts[1] = "w";
    } else {
        throw std::runtime_error("invalid side-to-move in FEN: " + fen);
    }
    if (parts.size() > 2) parts[2] = flip_castling_color(parts[2]);
    if (parts.size() > 3) parts[3] = flip_ep_vertical(parts[3]);
    return join_ws(parts);
}

std::string horizontal_flip_fen(const std::string& fen) {
    if (has_castling_rights(fen)) {
        throw std::runtime_error("horizontal flip requires no castling rights: " + fen);
    }
    auto parts = split_ws(fen);
    if (parts.size() < 2) throw std::runtime_error("invalid FEN: " + fen);
    parts[0] = horizontal_flip_placement(parts[0]);
    if (parts.size() > 3) parts[3] = flip_ep_horizontal(parts[3]);
    return join_ws(parts);
}

int mirror_vertical(int square) {
    return square ^ 56;
}

std::uint16_t halfkp_index(int king_square, int piece_square, int type, int relative_color) {
    if (king_square < 0 || king_square >= 64 || piece_square < 0 || piece_square >= 64 ||
        type < 0 || type >= 5 || relative_color < 0 || relative_color > 1) {
        throw std::runtime_error("invalid HalfKP index inputs");
    }
    return static_cast<std::uint16_t>(piece_square + ((type * 2 + relative_color) + king_square * 10) * 64);
}

Encoded encode_fen_halfkp(const std::string& fen) {
    auto parts = split_ws(fen);
    if (parts.size() < 2) throw std::runtime_error("invalid FEN: " + fen);
    if (parts[1] != "w" && parts[1] != "b") throw std::runtime_error("invalid side-to-move in FEN: " + fen);
    auto ranks = split_ranks(parts[0]);

    std::vector<Piece> pieces;
    std::array<int, 2> kings{-1, -1};

    for (int fen_rank = 0; fen_rank < 8; ++fen_rank) {
        int rank = 7 - fen_rank;
        int file = 0;
        const std::string& rank_text = ranks[static_cast<std::size_t>(fen_rank)];
        for (char ch : rank_text) {
            if (ch >= '1' && ch <= '8') {
                file += ch - '0';
                continue;
            }
            int type = piece_type(ch);
            int color = piece_color(ch);
            if (type < 0 || color < 0 || file >= 8) {
                throw std::runtime_error("invalid FEN placement: " + fen);
            }
            int square = rank * 8 + file;
            if (type == 5) {
                kings[static_cast<std::size_t>(color)] = square;
            } else {
                pieces.push_back(Piece{color, type, square});
            }
            ++file;
        }
        if (file != 8) throw std::runtime_error("invalid FEN rank width: " + fen);
    }

    if (kings[0] < 0 || kings[1] < 0) throw std::runtime_error("HalfKP requires both kings: " + fen);
    if (pieces.size() > MaxActive) throw std::runtime_error("too many non-king active pieces: " + fen);

    Encoded encoded;
    for (int perspective = 0; perspective < PerspectiveCount; ++perspective) {
        std::vector<std::uint16_t> active;
        active.reserve(pieces.size());
        if (perspective == WhitePerspective) {
            int king_square = kings[0];
            for (const Piece& p : pieces) {
                active.push_back(halfkp_index(king_square, p.square, p.type, p.color == 0 ? 0 : 1));
            }
        } else {
            int king_square = mirror_vertical(kings[1]);
            for (const Piece& p : pieces) {
                active.push_back(halfkp_index(king_square, mirror_vertical(p.square), p.type, p.color == 1 ? 0 : 1));
            }
        }
        std::sort(active.begin(), active.end());
        int count = static_cast<int>(active.size());
        if (perspective == WhitePerspective) encoded.white_active = count;
        if (perspective == BlackPerspective) encoded.black_active = count;
        for (int i = 0; i < count; ++i) {
            const int offset = perspective * MaxActive + i;
            encoded.indices[static_cast<std::size_t>(offset)] = active[static_cast<std::size_t>(i)];
            encoded.mask[static_cast<std::size_t>(offset)] = 1;
        }
    }
    encoded.stm = (parts[1] == "w") ? 1 : 0;
    return encoded;
}

std::string board_split_key(const std::string& fen) {
    auto parts = split_ws(fen);
    if (parts.empty()) throw std::runtime_error("invalid FEN: " + fen);
    return parts[0];
}

std::string canonical_split_key(const std::string& fen, bool include_horizontal) {
    std::vector<std::string> placements;
    std::string placement = board_split_key(fen);
    placements.push_back(placement);
    placements.push_back(color_flip_placement_vertical(placement));
    if (include_horizontal && !has_castling_rights(fen)) {
        std::string horizontal = horizontal_flip_placement(placement);
        placements.push_back(horizontal);
        placements.push_back(color_flip_placement_vertical(horizontal));
    }
    return *std::min_element(placements.begin(), placements.end());
}

std::uint64_t fnv1a64(const std::string& text) {
    std::uint64_t hash = 14695981039346656037ull;
    for (unsigned char ch : text) {
        hash ^= static_cast<std::uint64_t>(ch);
        hash *= 1099511628211ull;
    }
    return hash;
}

bool is_validation_position(const std::string& fen, int validation_permille, bool include_horizontal) {
    if (validation_permille <= 0) return false;
    if (validation_permille >= 1000) return true;
    return static_cast<int>(fnv1a64(canonical_split_key(fen, include_horizontal)) % 1000ull) < validation_permille;
}

std::pair<float, bool> normalize_label(double raw_pawns, double clip_cp) {
    if (!std::isfinite(raw_pawns)) throw std::runtime_error("label must be finite");
    double target_cp = raw_pawns * 100.0;
    double clipped_cp = std::min(clip_cp, std::max(-clip_cp, target_cp));
    return {static_cast<float>(clipped_cp / clip_cp), clipped_cp != target_cp};
}

std::string trim_crlf(std::string text) {
    while (!text.empty() && (text.back() == '\n' || text.back() == '\r')) {
        text.pop_back();
    }
    return text;
}

std::pair<std::string, double> split_csv_row(const std::string& line) {
    std::string cleaned = trim_crlf(line);
    std::size_t comma = cleaned.rfind(',');
    if (comma == std::string::npos) throw std::runtime_error("invalid CSV row");
    std::string fen = cleaned.substr(0, comma);
    const std::string raw_text = cleaned.substr(comma + 1);
    std::size_t consumed = 0;
    double raw = std::stod(raw_text, &consumed);
    while (consumed < raw_text.size() && std::isspace(static_cast<unsigned char>(raw_text[consumed]))) ++consumed;
    if (consumed != raw_text.size()) throw std::runtime_error("label must be numeric");
    if (!std::isfinite(raw)) throw std::runtime_error("label must be finite");
    return {std::move(fen), raw};
}

std::pair<std::string, double> parse_training_row(const RawRow& row) {
    try {
        auto parsed = split_csv_row(row.line);
        validate_training_example(parsed.first, parsed.second);
        return parsed;
    } catch (const std::exception& exc) {
        std::ostringstream msg;
        msg << row.file.string() << ":" << row.line_number << ": " << exc.what();
        throw std::runtime_error(msg.str());
    }
}

bool starts_with(const std::string& s, const std::string& prefix) {
    return s.rfind(prefix, 0) == 0;
}

std::vector<fs::path> iter_csv_files(const std::vector<std::string>& inputs) {
    std::vector<fs::path> files;
    for (const std::string& raw : inputs) {
        fs::path path(raw);
        if (fs::is_directory(path)) {
            std::vector<fs::path> dir_files;
            for (const auto& entry : fs::directory_iterator(path)) {
                if (!entry.is_regular_file()) continue;
                const std::string name = entry.path().filename().string();
                if (entry.path().extension() == ".csv") {
                    dir_files.push_back(entry.path());
                }
            }
            std::sort(dir_files.begin(), dir_files.end());
            files.insert(files.end(), dir_files.begin(), dir_files.end());
        } else {
            files.push_back(path);
        }
    }
    return files;
}

std::string npy_shape(std::initializer_list<std::uint64_t> dims) {
    std::ostringstream out;
    out << "(";
    std::size_t i = 0;
    for (std::uint64_t dim : dims) {
        if (i++) out << ", ";
        out << dim;
    }
    if (dims.size() == 1) out << ",";
    out << ")";
    return out.str();
}

std::vector<std::uint8_t> make_npy(const std::string& descr,
                                   const std::string& shape,
                                   const std::vector<std::uint8_t>& payload) {
    std::string header = "{'descr': '" + descr + "', 'fortran_order': False, 'shape': " + shape + ", }";
    const std::size_t preamble = 10;
    std::size_t header_len_with_newline = header.size() + 1;
    std::size_t pad = (16 - ((preamble + header_len_with_newline) % 16)) % 16;
    header.append(pad, ' ');
    header.push_back('\n');
    if (header.size() > std::numeric_limits<std::uint16_t>::max()) {
        throw std::runtime_error("NPY header too large");
    }

    std::vector<std::uint8_t> out;
    out.reserve(preamble + header.size() + payload.size());
    const unsigned char magic[] = {0x93, 'N', 'U', 'M', 'P', 'Y'};
    out.insert(out.end(), magic, magic + sizeof(magic));
    out.push_back(1);
    out.push_back(0);
    append_le<std::uint16_t>(out, static_cast<std::uint16_t>(header.size()));
    out.insert(out.end(), header.begin(), header.end());
    out.insert(out.end(), payload.begin(), payload.end());
    return out;
}

struct ZipEntry {
    std::string name;
    std::uint32_t crc = 0;
    std::uint32_t size = 0;
    std::uint32_t offset = 0;
};

void write_zip_entry(std::ofstream& out,
                     std::vector<ZipEntry>& entries,
                     const std::string& name,
                     const std::vector<std::uint8_t>& data) {
    if (data.size() > std::numeric_limits<std::uint32_t>::max()) {
        throw std::runtime_error("ZIP entry too large: " + name);
    }
    ZipEntry entry;
    entry.name = name;
    entry.crc = crc32_bytes(data.data(), data.size());
    entry.size = static_cast<std::uint32_t>(data.size());
    entry.offset = static_cast<std::uint32_t>(out.tellp());

    write_u32(out, 0x04034b50u);
    write_u16(out, 20);
    write_u16(out, 0);
    write_u16(out, 0);
    write_u16(out, 0);
    write_u16(out, 0);
    write_u32(out, entry.crc);
    write_u32(out, entry.size);
    write_u32(out, entry.size);
    write_u16(out, static_cast<std::uint16_t>(name.size()));
    write_u16(out, 0);
    out.write(name.data(), static_cast<std::streamsize>(name.size()));
    out.write(reinterpret_cast<const char*>(data.data()), static_cast<std::streamsize>(data.size()));

    entries.push_back(entry);
}

void write_npz(const fs::path& path,
               const std::vector<std::uint16_t>& indices,
               const std::vector<std::uint8_t>& mask,
               const std::vector<std::int8_t>& stm,
               const std::vector<float>& target,
               std::uint64_t rows) {
    fs::create_directories(path.parent_path());
    fs::path tmp = path;
    tmp += ".tmp";
    std::ofstream out(tmp, std::ios::binary);
    if (!out) throw std::runtime_error("could not open output shard: " + tmp.string());

    std::vector<ZipEntry> entries;

    std::vector<std::uint8_t> indices_payload;
    indices_payload.reserve(indices.size() * sizeof(std::uint16_t));
    for (std::uint16_t value : indices) append_le<std::uint16_t>(indices_payload, value);
    write_zip_entry(out, entries, "indices.npy",
                    make_npy("<u2", npy_shape({rows, 2, 30}), indices_payload));

    std::vector<std::uint8_t> mask_payload(mask.begin(), mask.end());
    write_zip_entry(out, entries, "mask.npy",
                    make_npy("|b1", npy_shape({rows, 2, 30}), mask_payload));

    std::vector<std::uint8_t> stm_payload;
    stm_payload.reserve(stm.size());
    for (std::int8_t value : stm) stm_payload.push_back(static_cast<std::uint8_t>(value));
    write_zip_entry(out, entries, "stm.npy",
                    make_npy("|i1", npy_shape({rows}), stm_payload));

    std::vector<std::uint8_t> target_payload;
    target_payload.reserve(target.size() * sizeof(float));
    for (float value : target) append_f32_le(target_payload, value);
    write_zip_entry(out, entries, "target_norm.npy",
                    make_npy("<f4", npy_shape({rows}), target_payload));

    std::uint32_t central_offset = static_cast<std::uint32_t>(out.tellp());
    for (const ZipEntry& entry : entries) {
        write_u32(out, 0x02014b50u);
        write_u16(out, 20);
        write_u16(out, 20);
        write_u16(out, 0);
        write_u16(out, 0);
        write_u16(out, 0);
        write_u16(out, 0);
        write_u32(out, entry.crc);
        write_u32(out, entry.size);
        write_u32(out, entry.size);
        write_u16(out, static_cast<std::uint16_t>(entry.name.size()));
        write_u16(out, 0);
        write_u16(out, 0);
        write_u16(out, 0);
        write_u16(out, 0);
        write_u32(out, 0);
        write_u32(out, entry.offset);
        out.write(entry.name.data(), static_cast<std::streamsize>(entry.name.size()));
    }
    std::uint32_t central_size = static_cast<std::uint32_t>(static_cast<std::uint32_t>(out.tellp()) - central_offset);
    write_u32(out, 0x06054b50u);
    write_u16(out, 0);
    write_u16(out, 0);
    write_u16(out, static_cast<std::uint16_t>(entries.size()));
    write_u16(out, static_cast<std::uint16_t>(entries.size()));
    write_u32(out, central_size);
    write_u32(out, central_offset);
    write_u16(out, 0);
    out.close();
    fs::rename(tmp, path);
}

struct ShardBuffer {
    fs::path output_dir;
    std::string prefix;
    int chunk_id = 0;
    int shard_rows = 200000;
    int shard_index = 0;
    std::vector<std::uint16_t> indices;
    std::vector<std::uint8_t> mask;
    std::vector<std::int8_t> stm;
    std::vector<float> target;
    std::uint64_t rows = 0;
    std::vector<std::string> written_files;

    ShardBuffer(const fs::path& output_dir_in, std::string prefix_in, int chunk_id_in, int shard_rows_in)
        : output_dir(output_dir_in),
          prefix(std::move(prefix_in)),
          chunk_id(chunk_id_in),
          shard_rows(shard_rows_in) {}

    void add(const Encoded& encoded, float target_norm) {
        indices.insert(indices.end(), encoded.indices.begin(), encoded.indices.end());
        mask.insert(mask.end(), encoded.mask.begin(), encoded.mask.end());
        stm.push_back(encoded.stm);
        target.push_back(target_norm);
        ++rows;
        if (rows >= static_cast<std::uint64_t>(shard_rows)) flush();
    }

    void flush() {
        if (rows == 0) return;
        std::ostringstream name;
        name << prefix << "_chunk_" << std::setw(6) << std::setfill('0') << chunk_id
             << "_" << std::setw(3) << std::setfill('0') << shard_index << ".npz";
        fs::path path = output_dir / name.str();
        write_npz(path, indices, mask, stm, target, rows);
        written_files.push_back(path.string());
        indices.clear();
        mask.clear();
        stm.clear();
        target.clear();
        rows = 0;
        ++shard_index;
    }
};

void merge_stats(Stats& total, const Stats& part) {
    total.source_rows += part.source_rows;
    total.rows += part.rows;
    total.augmented_rows += part.augmented_rows;
    total.train_rows += part.train_rows;
    total.val_rows += part.val_rows;
    total.clipped_rows += part.clipped_rows;
    total.horizontal_flip_eligible_source_rows += part.horizontal_flip_eligible_source_rows;
    total.horizontal_flip_skipped_castling_rows += part.horizontal_flip_skipped_castling_rows;
    total.horizontal_augmented_rows += part.horizontal_augmented_rows;
    total.color_horizontal_augmented_rows += part.color_horizontal_augmented_rows;
    if (part.raw_min) total.raw_min = total.raw_min ? std::min(*total.raw_min, *part.raw_min) : part.raw_min;
    if (part.raw_max) total.raw_max = total.raw_max ? std::max(*total.raw_max, *part.raw_max) : part.raw_max;
    for (const auto& [k, v] : part.side_to_move) total.side_to_move[k] += v;
    for (const auto& [k, v] : part.active_counts) total.active_counts[k] += v;
}

struct WorkQueue {
    std::mutex mutex;
    std::condition_variable cv;
    std::queue<Chunk> chunks;
    bool done = false;
};

struct WorkerResult {
    Stats stats;
    std::uint64_t files = 0;
};

void update_raw_minmax(Stats& stats, double raw) {
    stats.raw_min = stats.raw_min ? std::min(*stats.raw_min, raw) : std::optional<double>(raw);
    stats.raw_max = stats.raw_max ? std::max(*stats.raw_max, raw) : std::optional<double>(raw);
}

void process_position(const Options& opts,
                      const std::string& fen,
                      double raw_pawns,
                      bool is_augmented,
                      Stats& stats,
                      ShardBuffer& train,
                      ShardBuffer& val) {
    auto parts = split_ws(fen);
    if (parts.size() < 2) throw std::runtime_error("invalid FEN: " + fen);
    stats.side_to_move[parts[1]] += 1;

    auto [target_norm, clipped] = normalize_label(raw_pawns, opts.clip_cp);
    if (clipped) ++stats.clipped_rows;
    update_raw_minmax(stats, raw_pawns);

    Encoded encoded = encode_fen_halfkp(fen);
    std::ostringstream active_key;
    active_key << "w" << encoded.white_active << "_b" << encoded.black_active;
    stats.active_counts[active_key.str()] += 1;

    bool validation = is_validation_position(fen, opts.validation_permille, opts.augment_horizontal_flip);
    if (validation) {
        val.add(encoded, target_norm);
        ++stats.val_rows;
    } else {
        train.add(encoded, target_norm);
        ++stats.train_rows;
    }
    ++stats.rows;
    if (is_augmented) ++stats.augmented_rows;
}

WorkerResult process_chunk(const Options& opts, const Chunk& chunk) {
    WorkerResult result;
    ShardBuffer train(opts.output_dir, "train", chunk.id, opts.shard_rows);
    ShardBuffer val(opts.output_dir, "val", chunk.id, opts.shard_rows);

    for (const RawRow& row : chunk.rows) {
        auto [fen, raw] = parse_training_row(row);
        ++result.stats.source_rows;
        process_position(opts, fen, raw, false, result.stats, train, val);
        if (opts.augment_color_flip) {
            process_position(opts, color_flip_fen_vertical(fen), -raw, true, result.stats, train, val);
        }
        if (opts.augment_horizontal_flip) {
            if (!has_castling_rights(fen)) {
                ++result.stats.horizontal_flip_eligible_source_rows;
                std::string horizontal = horizontal_flip_fen(fen);
                process_position(opts, horizontal, raw, true, result.stats, train, val);
                ++result.stats.horizontal_augmented_rows;
                if (opts.augment_color_flip) {
                    process_position(opts, color_flip_fen_vertical(horizontal), -raw, true, result.stats, train, val);
                    ++result.stats.color_horizontal_augmented_rows;
                }
            } else {
                ++result.stats.horizontal_flip_skipped_castling_rows;
            }
        }
    }

    train.flush();
    val.flush();
    result.files = train.written_files.size() + val.written_files.size();
    return result;
}

std::string json_escape(const std::string& text) {
    std::ostringstream out;
    for (char ch : text) {
        switch (ch) {
            case '\\': out << "\\\\"; break;
            case '"': out << "\\\""; break;
            case '\n': out << "\\n"; break;
            case '\r': out << "\\r"; break;
            case '\t': out << "\\t"; break;
            default: out << ch; break;
        }
    }
    return out.str();
}

void write_json_map(std::ostream& out, const std::map<std::string, std::uint64_t>& map, int indent) {
    out << "{";
    if (!map.empty()) out << "\n";
    std::size_t i = 0;
    for (const auto& [key, value] : map) {
        out << std::string(indent + 2, ' ') << "\"" << json_escape(key) << "\": " << value;
        if (++i != map.size()) out << ",";
        out << "\n";
    }
    if (!map.empty()) out << std::string(indent, ' ');
    out << "}";
}

void write_manifest(const fs::path& path,
                    const Options& opts,
                    const std::vector<fs::path>& files,
                    const Stats& stats,
                    double elapsed) {
    std::ofstream out(path);
    if (!out) throw std::runtime_error("could not write manifest: " + path.string());
    out << std::fixed << std::setprecision(6);
    out << "{\n";
    out << "  \"active_counts\": ";
    write_json_map(out, stats.active_counts, 2);
    out << ",\n";
    out << "  \"augment_color_flip\": " << (opts.augment_color_flip ? "true" : "false") << ",\n";
    out << "  \"augment_horizontal_flip\": " << (opts.augment_horizontal_flip ? "true" : "false") << ",\n";
    out << "  \"augmented_rows\": " << stats.augmented_rows << ",\n";
    out << "  \"chunk_rows\": " << opts.chunk_rows << ",\n";
    out << "  \"clip_cp\": " << opts.clip_cp << ",\n";
    out << "  \"clip_pawns\": 30.000000,\n";
    out << "  \"clipped_rows\": " << stats.clipped_rows << ",\n";
    out << "  \"color_horizontal_augmented_rows\": " << stats.color_horizontal_augmented_rows << ",\n";
    out << "  \"compression\": \"none\",\n";
    out << "  \"data_contract_version\": 1,\n";
    out << "  \"feature_count\": " << FeatureCount << ",\n";
    out << "  \"feature_set\": \"HalfKP\",\n";
    out << "  \"files\": [";
    for (std::size_t i = 0; i < files.size(); ++i) {
        if (i) out << ", ";
        out << "\"" << json_escape(files[i].string()) << "\"";
    }
    out << "],\n";
    out << "  \"horizontal_augmented_rows\": " << stats.horizontal_augmented_rows << ",\n";
    out << "  \"horizontal_flip_eligible_source_rows\": " << stats.horizontal_flip_eligible_source_rows << ",\n";
    out << "  \"horizontal_flip_skipped_castling_rows\": " << stats.horizontal_flip_skipped_castling_rows << ",\n";
    out << "  \"label_mode\": \"cp_clip\",\n";
    out << "  \"label_pawn_scale\": 30.000000,\n";
    out << "  \"label_pov\": \"white\",\n";
    out << "  \"raw_label_unit\": \"pawns\",\n";
    out << "  \"max_active_per_perspective\": " << MaxActive << ",\n";
    out << "  \"max_rows\": " << opts.max_rows << ",\n";
    out << "  \"output_scale_cp\": " << opts.clip_cp << ",\n";
    out << "  \"parallel_workers\": " << opts.workers << ",\n";
    out << "  \"perspective_order\": \"white_black\",\n";
    out << "  \"perspectives\": " << PerspectiveCount << ",\n";
    out << "  \"preprocess_mode\": \"cpp_parallel\",\n";
    out << "  \"raw_max\": ";
    if (stats.raw_max) out << *stats.raw_max; else out << "null";
    out << ",\n";
    out << "  \"raw_min\": ";
    if (stats.raw_min) out << *stats.raw_min; else out << "null";
    out << ",\n";
    out << "  \"rows\": " << stats.rows << ",\n";
    out << "  \"rows_per_second\": " << (elapsed > 0.0 ? static_cast<double>(stats.rows) / elapsed : 0.0) << ",\n";
    out << "  \"shard_rows\": " << opts.shard_rows << ",\n";
    out << "  \"side_to_move\": ";
    write_json_map(out, stats.side_to_move, 2);
    out << ",\n";
    out << "  \"source_rows\": " << stats.source_rows << ",\n";
    out << "  \"source_rows_per_second\": " << (elapsed > 0.0 ? static_cast<double>(stats.source_rows) / elapsed : 0.0) << ",\n";
    out << "  \"split_key\": \"symmetry_canonical_piece_placement\",\n";
    out << "  \"target_scale_cp\": " << opts.clip_cp << ",\n";
    out << "  \"train_rows\": " << stats.train_rows << ",\n";
    out << "  \"val_rows\": " << stats.val_rows << ",\n";
    out << "  \"validation_hash\": \"fnv1a64_canonical_symmetry_v1\",\n";
    out << "  \"validation_permille\": " << opts.validation_permille << "\n";
    out << "}\n";
}

bool output_dir_has_existing_shards(const fs::path& dir) {
    if (!fs::exists(dir)) return false;
    if (fs::exists(dir / "manifest.json")) return true;
    for (const auto& entry : fs::directory_iterator(dir)) {
        if (!entry.is_regular_file()) continue;
        std::string name = entry.path().filename().string();
        if ((starts_with(name, "train_") || starts_with(name, "val_")) && entry.path().extension() == ".npz") {
            return true;
        }
    }
    return false;
}

void print_usage() {
    std::cerr
        << "usage: halfkp_preprocess --input <csv-or-dir>... --output-dir <dir> [options]\n"
        << "options:\n"
        << "  --clip-cp <float>\n"
        << "  --augment-color-flip\n"
        << "  --augment-horizontal-flip\n"
        << "  --workers <int>\n"
        << "  --validation-permille <0..1000>\n"
        << "  --shard-rows <int>\n"
        << "  --max-rows <int>       0 means all\n"
        << "  --chunk-rows <int>\n"
        << "  --compression none\n";
}

Options parse_args(int argc, char** argv) {
    Options opts;
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        auto need_value = [&](const std::string& name) -> std::string {
            if (i + 1 >= argc) throw std::runtime_error("missing value for " + name);
            return argv[++i];
        };

        if (arg == "--help" || arg == "-h") {
            print_usage();
            std::exit(0);
        } else if (arg == "--input") {
            while (i + 1 < argc) {
                std::string next = argv[i + 1];
                if (starts_with(next, "--")) break;
                opts.inputs.push_back(argv[++i]);
            }
        } else if (arg == "--output-dir") {
            opts.output_dir = need_value(arg);
        } else if (arg == "--clip-cp") {
            opts.clip_cp = std::stod(need_value(arg));
        } else if (arg == "--augment-color-flip") {
            opts.augment_color_flip = true;
        } else if (arg == "--augment-horizontal-flip") {
            opts.augment_horizontal_flip = true;
        } else if (arg == "--workers") {
            opts.workers = std::stoi(need_value(arg));
        } else if (arg == "--validation-permille") {
            opts.validation_permille = std::stoi(need_value(arg));
        } else if (arg == "--shard-rows") {
            opts.shard_rows = std::stoi(need_value(arg));
        } else if (arg == "--max-rows") {
            opts.max_rows = std::stoll(need_value(arg));
        } else if (arg == "--chunk-rows") {
            opts.chunk_rows = std::stoi(need_value(arg));
        } else if (arg == "--compression") {
            opts.compression = need_value(arg);
        } else if (arg == "--label-mode") {
            std::string mode = need_value(arg);
            if (mode != "cp_clip") throw std::runtime_error("C++ preprocessor v1 only supports --label-mode cp_clip");
        } else if (arg == "--label-pawn-scale" || arg == "--clip-pawns" || arg == "--max-in-flight") {
            (void)need_value(arg);
        } else {
            throw std::runtime_error("unknown argument: " + arg);
        }
    }

    if (opts.inputs.empty()) throw std::runtime_error("--input is required");
    if (opts.clip_cp <= 0.0) throw std::runtime_error("--clip-cp must be positive");
    if (opts.workers <= 0) throw std::runtime_error("--workers must be positive");
    if (opts.validation_permille < 0 || opts.validation_permille > 1000) {
        throw std::runtime_error("--validation-permille must be in 0..1000");
    }
    if (opts.shard_rows <= 0) throw std::runtime_error("--shard-rows must be positive");
    if (opts.max_rows < 0) throw std::runtime_error("--max-rows must be zero or greater");
    if (opts.chunk_rows <= 0) throw std::runtime_error("--chunk-rows must be positive");
    if (opts.compression != "none") {
        throw std::runtime_error("C++ preprocessor v1 only supports --compression none");
    }
    return opts;
}

}  // namespace

#ifdef SHAKEYBOT_STREAM
#include "stream.inc"
#else
int main(int argc, char** argv) {
    try {
        init_crc32_table();
        Options opts = parse_args(argc, argv);
        const std::vector<fs::path> files = iter_csv_files(opts.inputs);
        if (files.empty()) {
            std::cerr << "no input CSV files found\n";
            return 2;
        }
        if (output_dir_has_existing_shards(opts.output_dir)) {
            throw std::runtime_error("preprocess output dir must be empty: " + opts.output_dir.string());
        }
        fs::create_directories(opts.output_dir);

        WorkQueue queue;
        const std::size_t max_queued_chunks = static_cast<std::size_t>(std::max(1, opts.workers * 2));
        std::mutex stats_mutex;
        std::mutex error_mutex;
        std::exception_ptr worker_error;
        std::atomic<bool> abort_requested{false};
        Stats total;
        std::atomic<int> submitted{0};
        std::atomic<int> completed{0};
        auto started = std::chrono::steady_clock::now();

        auto worker_fn = [&]() {
            while (true) {
                try {
                    Chunk chunk;
                    {
                        std::unique_lock<std::mutex> lock(queue.mutex);
                        queue.cv.wait(lock, [&]() { return queue.done || !queue.chunks.empty(); });
                        if (queue.chunks.empty()) {
                            if (queue.done) return;
                            continue;
                        }
                        chunk = std::move(queue.chunks.front());
                        queue.chunks.pop();
                        queue.cv.notify_all();
                    }

                    WorkerResult result = process_chunk(opts, chunk);
                    int done_count = ++completed;
                    {
                        std::lock_guard<std::mutex> lock(stats_mutex);
                        merge_stats(total, result.stats);
                        double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
                        std::cout << "completed chunk " << chunk.id
                                  << " source_rows=" << result.stats.source_rows
                                  << " rows=" << result.stats.rows
                                  << " files=" << result.files
                                  << " (" << done_count << "/" << submitted.load() << ")"
                                  << " elapsed=" << std::fixed << std::setprecision(1) << elapsed << "s"
                                  << " total_rows=" << total.rows
                                  << " augmented_rows=" << total.augmented_rows
                                  << " rows/s=" << (elapsed > 0.0 ? static_cast<double>(total.rows) / elapsed : 0.0)
                                  << " source_rows/s=" << (elapsed > 0.0 ? static_cast<double>(total.source_rows) / elapsed : 0.0)
                                  << "\n";
                    }
                } catch (...) {
                    {
                        std::lock_guard<std::mutex> lock(error_mutex);
                        if (!worker_error) worker_error = std::current_exception();
                    }
                    abort_requested.store(true);
                    {
                        std::lock_guard<std::mutex> lock(queue.mutex);
                        queue.done = true;
                        std::queue<Chunk> empty;
                        std::swap(queue.chunks, empty);
                    }
                    queue.cv.notify_all();
                    return;
                }
            }
        };

        std::vector<std::thread> workers;
        for (int i = 0; i < opts.workers; ++i) {
            workers.emplace_back(worker_fn);
        }

        int chunk_id = 0;
        std::int64_t source_rows = 0;
        std::vector<RawRow> chunk_rows;
        chunk_rows.reserve(static_cast<std::size_t>(opts.chunk_rows));

        auto submit_chunk = [&]() {
            if (chunk_rows.empty()) return;
            if (abort_requested.load()) return;
            Chunk chunk;
            chunk.id = chunk_id++;
            chunk.rows.swap(chunk_rows);
            chunk_rows.reserve(static_cast<std::size_t>(opts.chunk_rows));
            {
                std::unique_lock<std::mutex> lock(queue.mutex);
                queue.cv.wait(lock, [&]() {
                    return abort_requested.load() || queue.chunks.size() < max_queued_chunks;
                });
                if (abort_requested.load()) return;
                queue.chunks.push(std::move(chunk));
            }
            ++submitted;
            queue.cv.notify_one();
        };

        std::exception_ptr producer_error;
        try {
            for (const fs::path& file : files) {
                if (abort_requested.load()) break;
                if (opts.max_rows && source_rows >= opts.max_rows) break;
                std::cout << "queue " << file.string() << "\n";
                std::ifstream in(file);
                if (!in) throw std::runtime_error("could not open input CSV: " + file.string());
                std::string header;
                std::getline(in, header);
                header = trim_crlf(header);
                if (header != "board,cp") {
                    throw std::runtime_error("unexpected header in " + file.string() + ": " + header);
                }
                std::string line;
                std::uint64_t row_number = 1;
                while ((!opts.max_rows || source_rows < opts.max_rows) && std::getline(in, line)) {
                    if (abort_requested.load()) break;
                    ++row_number;
                    chunk_rows.push_back(RawRow{std::move(line), file, row_number});
                    ++source_rows;
                    if (static_cast<int>(chunk_rows.size()) >= opts.chunk_rows) {
                        submit_chunk();
                    }
                }
                if (in.bad()) throw std::runtime_error("could not read input CSV: " + file.string());
            }
            submit_chunk();
        } catch (...) {
            producer_error = std::current_exception();
            abort_requested.store(true);
        }

        {
            std::lock_guard<std::mutex> lock(queue.mutex);
            queue.done = true;
            if (producer_error) {
                std::queue<Chunk> empty;
                std::swap(queue.chunks, empty);
            }
        }
        queue.cv.notify_all();
        for (auto& worker : workers) worker.join();
        if (producer_error) {
            std::rethrow_exception(producer_error);
        }
        if (worker_error) {
            std::rethrow_exception(worker_error);
        }

        double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
        fs::path manifest = opts.output_dir / "manifest.json";
        write_manifest(manifest, opts, files, total, elapsed);
        std::cout << "wrote " << manifest.string() << "\n";
        std::cout << "source_rows = " << total.source_rows << "\n";
        std::cout << "rows = " << total.rows << "\n";
        std::cout << "train_rows = " << total.train_rows << "\n";
        std::cout << "val_rows = " << total.val_rows << "\n";
        std::cout << "rows_per_second = " << (elapsed > 0.0 ? static_cast<double>(total.rows) / elapsed : 0.0) << "\n";
        return 0;
    } catch (const std::exception& exc) {
        std::cerr << "error: " << exc.what() << "\n";
        return 1;
    }
}
#endif
