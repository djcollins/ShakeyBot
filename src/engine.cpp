#include <chrono>
#include <algorithm>
#include <cmath>
#include <thread>
#include <sstream>

#include "fast_engine/engine.hpp"

namespace fast_engine
{

    namespace
    {
        struct RootIterationTelemetry
        {
            int aspiration_retries = 0;
            int aspiration_fail_lows = 0;
            int aspiration_fail_highs = 0;
            Score score_jump = 0;
            Score best_move_gap = 0;
            double best_move_subtree_share = 0.0;
            std::uint8_t root_tt_quality = ROOT_TTQ_NONE;
        };

        static bool valid_search_position(const chess::Board &board) noexcept
        {
            using chess::Color;
            using chess::PieceType;

            if (board.pieces(PieceType::KING, Color::WHITE).count() != 1 ||
                board.pieces(PieceType::KING, Color::BLACK).count() != 1)
                return false;

            constexpr std::uint64_t BACK_RANKS = 0xFF000000000000FFULL;
            if (board.pieces(PieceType::PAWN).getBits() & BACK_RANKS)
                return false;

            const chess::Square white_king = board.kingSq(Color::WHITE);
            const chess::Square black_king = board.kingSq(Color::BLACK);
            if (static_cast<bool>(chess::attacks::king(white_king) &
                                  chess::Bitboard::fromSquare(black_king)))
                return false;

            const bool white_in_check = board.isAttacked(white_king, Color::BLACK);
            const bool black_in_check = board.isAttacked(black_king, Color::WHITE);
            if (white_in_check && black_in_check)
                return false;
            return !((board.sideToMove() == Color::WHITE && black_in_check) ||
                     (board.sideToMove() == Color::BLACK && white_in_check));
        }

        static Score score_abs(Score value) noexcept
        {
            return value < 0 ? -value : value;
        }

        static Score initial_root_aspiration_window(int depth,
                                                    const RootIterationTelemetry &previous)
        {
            Score window = 50;
            const Score jump = score_abs(previous.score_jump);
            const int fail_count = previous.aspiration_fail_lows + previous.aspiration_fail_highs;

            if (depth >= 6)
            {
                if (jump >= 160)
                    window += 64;
                else if (jump >= 100)
                    window += 44;
                else if (jump >= 60)
                    window += 24;
                else if (jump <= 14 && previous.aspiration_retries == 0 && depth >= 10)
                    window -= 6;

                if (previous.aspiration_retries > 0 || fail_count > 0)
                    window += static_cast<Score>(20 * previous.aspiration_retries + 12 * fail_count);

                if (previous.best_move_gap > 0)
                {
                    if (previous.best_move_gap <= 20)
                        window += 16;
                    else if (previous.best_move_gap <= 45)
                        window += 8;
                    else if (previous.best_move_gap >= 130 && jump <= 14 &&
                             previous.aspiration_retries == 0 && depth >= 10)
                        window -= 8;
                }

                if (previous.best_move_subtree_share >= 0.70 &&
                    previous.best_move_gap > 0 && previous.best_move_gap <= 45)
                {
                    window += 8;
                }
            }

            return std::clamp(window, Score(36), Score(180));
        }

        static Score widen_root_aspiration_window(Score window) noexcept
        {
            return std::min<Score>(Score(1200), window * 2 + 16);
        }

        struct RootTimeAllocation
        {
            double target_multiplier = 1.0;
            double min_scale = 0.60;
            double max_scale = 1.15;
        };

        static RootTimeAllocation root_time_adjustment(int completed_depth,
                                                       int pv_stable_depths,
                                                       const SearchStats &iter_stats,
                                                       const RootIterationTelemetry &telemetry)
        {
            RootTimeAllocation out{};

            if (completed_depth < 6 || iter_stats.root_branching_factor <= 1)
                return out;

            const Score jump = score_abs(telemetry.score_jump);
            const int aspiration_chaos = telemetry.aspiration_retries +
                                         telemetry.aspiration_fail_lows +
                                         telemetry.aspiration_fail_highs;

            const bool gap_known = telemetry.best_move_gap > 0;
            const bool tight_gap = gap_known && telemetry.best_move_gap <= 24;
            const bool medium_gap = gap_known && telemetry.best_move_gap <= 60;
            const bool clear_gap = gap_known && telemetry.best_move_gap >= 110;

            const bool dominant_best = telemetry.best_move_subtree_share >= 0.58;
            const bool diffuse_root = telemetry.best_move_subtree_share > 0.0 &&
                                      telemetry.best_move_subtree_share <= 0.36;

            const bool stable_jump = jump <= 16;
            const bool volatile_jump = jump >= 70;
            const bool severe_jump = jump >= 130;

            const bool aspiration_calm = aspiration_chaos == 0 && telemetry.aspiration_retries == 0;
            const bool aspiration_busy = aspiration_chaos >= 1;
            const bool aspiration_chaotic = aspiration_chaos >= 3 || telemetry.aspiration_retries >= 2;

            const bool stable_pv = pv_stable_depths >= 5;
            const bool very_stable_pv = pv_stable_depths >= 7;
            const bool root_wobble_free = iter_stats.best_move_changes == 0;

            if (aspiration_busy)
                out.target_multiplier *= 1.04;
            if (aspiration_chaotic)
                out.target_multiplier *= 1.08;

            if (volatile_jump)
                out.target_multiplier *= 1.06;
            if (severe_jump)
                out.target_multiplier *= 1.06;

            if (tight_gap)
                out.target_multiplier *= 1.10;
            else if (medium_gap && !dominant_best)
                out.target_multiplier *= 1.04;
            else if (clear_gap && dominant_best &&
                     stable_jump && aspiration_calm && stable_pv && root_wobble_free)
                out.target_multiplier *= 0.88;
            else if (gap_known && telemetry.best_move_gap >= 70 && dominant_best &&
                     stable_jump && aspiration_calm && stable_pv && root_wobble_free)
                out.target_multiplier *= 0.95;

            if (diffuse_root && (!gap_known || telemetry.best_move_gap <= 45))
                out.target_multiplier *= 1.05;

            if (aspiration_chaotic || severe_jump || tight_gap || diffuse_root)
                out.max_scale = 1.35;
            if ((aspiration_chaotic && volatile_jump) || (tight_gap && diffuse_root))
                out.max_scale = 1.50;

            if (clear_gap && dominant_best &&
                stable_jump && aspiration_calm && very_stable_pv && root_wobble_free)
            {
                out.min_scale = 0.45;
                out.max_scale = 1.00;
            }
            else if (gap_known && telemetry.best_move_gap >= 70 && dominant_best &&
                     stable_jump && aspiration_calm && stable_pv && root_wobble_free)
            {
                out.min_scale = 0.52;
                out.max_scale = std::min(out.max_scale, 1.05);
            }

            out.target_multiplier = std::clamp(out.target_multiplier, 0.72, 1.50);
            return out;
        }
    } // namespace

    TimeBudget compute_time_budget(const SearchLimits &limits,
                                   chess::Color side_to_move,
                                   const EngineConfig &cfg)
    {
        TimeBudget tb{};
        tb.overhead_ms = std::max(0, cfg.move_overhead_ms);

        // Movetime overrides everything else.
        if (limits.movetime_ms >= 0)
        {
            tb.enabled = true;
            const int available = std::max(0, limits.movetime_ms - tb.overhead_ms);
            tb.hard_ms = available;
            tb.soft_ms = static_cast<int>((static_cast<std::int64_t>(available) * 95) / 100);
            return tb;
        }

        const int my_time_raw = (side_to_move == chess::Color::WHITE) ? limits.wtime_ms : limits.btime_ms;
        if (my_time_raw < 0)
            return tb;

        tb.enabled = true;

        const int my_time = std::max(0, my_time_raw);
        const int my_inc_raw = (side_to_move == chess::Color::WHITE) ? limits.winc_ms : limits.binc_ms;
        const int my_inc = std::max(0, my_inc_raw);

        const int available = std::max(0, my_time - tb.overhead_ms);

        // Default moves-to-go if unknown.
        // Bias higher so early game time usage is more conservative.
        const int mtg = (limits.movestogo > 0) ? limits.movestogo : 64;

        // Soft budget: time slice plus a fraction of increment.
        long long soft = 0;
        soft += static_cast<long long>(available) / static_cast<long long>(mtg + 1);
        soft += (static_cast<long long>(my_inc) * 6) / 10; // 0.6 * increment

        // Hard budget: allow extension beyond soft, but cap aggressively.
        long long hard = (soft * 2); // 2.0x

        // Caps to prevent pathological long thinks when a lot of time remains.
        hard = std::min<long long>(hard, available);
        hard = std::min<long long>(hard, my_time / 4); // <= 25% of remaining time
        hard = std::min<long long>(hard, soft * 4);    // <= 4x soft

        if (hard < 0)
            hard = 0;
        if (soft < 0)
            soft = 0;
        if (soft > hard)
            soft = hard;

        tb.soft_ms = static_cast<int>(soft);
        tb.hard_ms = static_cast<int>(hard);
        return tb;
    }

    static bool is_legal_move(const chess::Board &board, chess::Move move)
    {
        if (move == chess::Move::NO_MOVE)
            return false;
        const chess::Piece moving = board.at(move.from());
        if (moving == chess::Piece::NONE)
            return false;

        chess::Movelist moves;
        const int piece_mask = 1 << static_cast<int>(moving.type());
        const bool capture = board.isCapture(move) || move.typeOf() == chess::Move::ENPASSANT;
        if (capture)
            chess::movegen::legalmoves<chess::movegen::MoveGenType::CAPTURE>(moves, board, piece_mask);
        else
            chess::movegen::legalmoves<chess::movegen::MoveGenType::QUIET>(moves, board, piece_mask);
        for (const auto &m : moves)
        {
            if (m == move)
                return true;
        }
        return false;
    }

    static std::uint8_t classify_root_tt_quality(const std::optional<TTEntry> &entry,
                                                 int root_depth)
    {
        if (!entry.has_value() || !entry->hasMove)
            return ROOT_TTQ_NONE;

        const int trusted_depth = std::max(1, root_depth - 2);
        if (entry->current_generation && entry->flag == TT_EXACT && entry->depth >= trusted_depth)
            return ROOT_TTQ_TRUSTED_PV;
        if ((entry->flag == TT_EXACT && entry->depth >= trusted_depth) ||
            (entry->current_generation && entry->depth >= trusted_depth))
            return ROOT_TTQ_DEEP;
        if (entry->current_generation)
            return ROOT_TTQ_BOUND;
        return ROOT_TTQ_MOVE_ONLY;
    }

    static void summarize_root_iteration(const std::vector<RootMove> &root_moves,
                                         chess::Move best_move,
                                         Score best_score,
                                         RootIterationTelemetry &telemetry)
    {
        Score second_score = -SEARCH_INF;
        bool have_second = false;
        std::uint64_t total_nodes = 0;
        std::uint64_t best_nodes = 0;
        int searched_count = 0;

        for (const RootMove &rm : root_moves)
        {
            if (!rm.was_searched)
                continue;

            ++searched_count;
            total_nodes += rm.subtree_nodes;

            if (rm.move == best_move)
            {
                best_nodes = rm.subtree_nodes;
                continue;
            }

            if (!have_second || rm.last_score > second_score)
            {
                second_score = rm.last_score;
                have_second = true;
            }
        }

        telemetry.best_move_gap = have_second ? (best_score - second_score) : 0;
        if (total_nodes > 0)
            telemetry.best_move_subtree_share = static_cast<double>(best_nodes) / static_cast<double>(total_nodes);
        else if (searched_count == 1)
            telemetry.best_move_subtree_share = 1.0;
    }

    static std::string build_pv_uci(chess::Board root,
                                    const TranspositionTable &tt,
                                    chess::Move root_best,
                                    int max_len)
    {
        std::string pv;
        pv.reserve(static_cast<std::size_t>(max_len) * 6U);
        int written = 0;

        if (root_best != chess::Move::NO_MOVE && is_legal_move(root, root_best))
        {
            pv += chess::uci::moveToUci(root_best);
            ++written;
            root.makeMove(root_best);
        }
        else
        {
            return "";
        }

        std::array<std::uint64_t, 18> seen{};
        int seen_count = 1;
        seen[0] = root.hash();

        while (written < max_len)
        {
            const auto entry = tt.probe(root.hash());
            if (!entry.has_value() || !entry->hasMove)
                break;
            const chess::Move move = entry->bestMove;
            if (!is_legal_move(root, move))
                break;

            // Stop PV extraction if the TT line loops back to a seen position.
            root.makeMove(move);
            const std::uint64_t hash = root.hash();
            bool repeated = false;
            for (int i = 0; i < seen_count; ++i)
            {
                if (seen[i] == hash)
                {
                    repeated = true;
                    break;
                }
            }
            if (repeated)
                break;
            if (seen_count < static_cast<int>(seen.size()))
                seen[seen_count++] = hash;

            pv += ' ';
            pv += chess::uci::moveToUci(move);
            ++written;
        }

        return pv;
    }

    static chess::Move probe_root_tt_move(const chess::Board &board,
                                          const TranspositionTable &tt)
    {
        const auto e = tt.probe(board.hash());
        if (e && e->hasMove)
            return e->bestMove;
        return chess::Move::NO_MOVE;
    }

    static void reorder_root_moves(std::vector<RootMove> &root_moves,
                                   chess::Move pv_move,
                                   chess::Move tt_move,
                                   bool use_last_scores)
    {
        if (root_moves.size() <= 1)
            return;

        std::stable_sort(root_moves.begin(), root_moves.end(),
                         [&](const RootMove &a, const RootMove &b)
                         {
                             if (a.tb_available != b.tb_available)
                                 return a.tb_available;
                             if (a.tb_available && b.tb_available && a.tb_rank != b.tb_rank)
                                 return a.tb_rank > b.tb_rank;

                             const bool a_pv = (pv_move != chess::Move::NO_MOVE && a.move == pv_move);
                             const bool b_pv = (pv_move != chess::Move::NO_MOVE && b.move == pv_move);
                             if (a_pv != b_pv)
                                 return a_pv;

                             const Score a_score = (use_last_scores && a.was_searched) ? a.last_score : a.previous_score;
                             const Score b_score = (use_last_scores && b.was_searched) ? b.last_score : b.previous_score;
                             if (a_score != b_score)
                                 return a_score > b_score;

                             const bool a_tt = (tt_move != chess::Move::NO_MOVE && a.move == tt_move);
                             const bool b_tt = (tt_move != chess::Move::NO_MOVE && b.move == tt_move);
                             if (a_tt != b_tt)
                                 return a_tt;

                             return false;
                         });
    }

    static void commit_root_iteration(std::vector<RootMove> &root_moves)
    {
        for (RootMove &rm : root_moves)
        {
            if (rm.was_searched)
                rm.previous_score = rm.last_score;
            rm.was_searched = false;
            rm.subtree_nodes = 0;
        }
    }

    Engine::Engine()
        : config_(),
          tt_()
    {
        resizeTT_MB(static_cast<std::size_t>(config_.hash_mb));
    }

    Engine::Engine(const EngineConfig &cfg)
        : config_(cfg),
          tt_()
    {
        resizeTT_MB(static_cast<std::size_t>(config_.hash_mb));
    }

    void Engine::setConfig(const EngineConfig &cfg)
    {
        config_ = cfg;
    }

    void Engine::clearTT()
    {
        tt_.clear();
    }

    void Engine::resizeTT(std::size_t maxEntries)
    {
        tt_.resize(maxEntries);
    }
    void Engine::resizeTT_MB(std::size_t mb)
    {
        if (mb < 1)
            mb = 1;
        tt_.resize(TranspositionTable::entries_for_mb(mb));
        config_.hash_mb = static_cast<int>(mb);
    }
    bool Engine::search_position(chess::Board &board,
                                 int depth,
                                 SearchResult &result,
                                 std::atomic<bool> *external_stop,
                                 IterationCallback on_iter)
    {
        result = SearchResult{};
        if (!valid_search_position(board))
            return false;

        const int max_depth = std::clamp(depth > 0 ? depth : config_.search_depth, 1, 128);

        // Depth-only search, but still allow an external stop request (UCI "stop").
        SearchControl control{};
        control.time_enabled = false;
        // Even in non-timed modes (depth / infinite / ponder), we still want sane
        // per-iteration "info time"/"nps". search_position_impl() measures elapsed
        // time from control.start whenever a control object is provided.
        control.start = std::chrono::steady_clock::now();
        control.external_stop = external_stop;

        return search_position_impl(board,
                                    max_depth,
                                    (external_stop ? &control : nullptr),
                                    result,
                                    on_iter,
                                    /*keep_searching_at_max_depth=*/false);
    }

    bool Engine::search_position_fen(const std::string &fen,
                                     int depth,
                                     SearchResult &result)
    {
        result = SearchResult{};
        chess::Board b;
        if (!b.setFen(fen) || !valid_search_position(b))
            return false;
        return search_position(b, depth, result);
    }

    bool Engine::search_position(chess::Board &board,
                                 const SearchLimits &limits,
                                 SearchResult &result,
                                 std::atomic<bool> *external_stop,
                                 IterationCallback on_iter)
    {
        result = SearchResult{};
        if (!valid_search_position(board))
            return false;

        const bool want_infinite = limits.infinite || limits.ponder;
        const auto stm = board.sideToMove();
        const TimeBudget tb = want_infinite ? TimeBudget{} : compute_time_budget(limits, stm, config_);

        // With no explicit constraint, retain the configured fixed-depth fallback.
        if (!want_infinite && limits.depth <= 0 && !tb.enabled && limits.node_limit == 0)
        {
            return search_position(board, config_.search_depth, result, external_stop, on_iter);
        }

        SearchControl control{};
        control.start = std::chrono::steady_clock::now();
        control.external_stop = external_stop;
        control.node_limit = limits.node_limit;
        if (tb.enabled)
        {
            control.time_enabled = true;
            control.soft_deadline = control.start + std::chrono::milliseconds(tb.soft_ms);
            control.hard_deadline = control.start + std::chrono::milliseconds(tb.hard_ms);
        }

        constexpr int ABS_MAX_DEPTH = 128;
        const int max_depth = want_infinite
                                  ? ABS_MAX_DEPTH
                                  : (limits.depth > 0
                                         ? std::min(limits.depth, ABS_MAX_DEPTH)
                                         : ((config_.max_depth_timed > 0)
                                                ? config_.max_depth_timed
                                                : ABS_MAX_DEPTH));
        const bool have_control = external_stop || tb.enabled || limits.node_limit > 0;
        const bool keep_searching = want_infinite && external_stop && limits.node_limit == 0;
        return search_position_impl(board,
                                    max_depth,
                                    have_control ? &control : nullptr,
                                    result,
                                    on_iter,
                                    keep_searching);
    }

    bool Engine::search_position_impl(chess::Board &board,
                                      int max_depth,
                                      SearchControl *control,
                                      SearchResult &result,
                                      const IterationCallback &on_iter,
                                      bool keep_searching_at_max_depth)
    {
        prepare_search_evaluation(config_, tt_);
        tt_.new_search();
        const bool use_quiescence = config_.use_quiescence;

        // Best info from the *deepest* completed iteration
        chess::Move best_move{};
        Score best_score = 0;
        bool has_best = false;

        // Aggregated stats over all iterations
        SearchStats total_stats{};
        total_stats.root_branching_factor = 0;
        RootIterationTelemetry final_root_telemetry{};
        int total_aspiration_retries = 0;
        int total_aspiration_fail_lows = 0;
        int total_aspiration_fail_highs = 0;

        const auto start = (control ? control->start : std::chrono::steady_clock::now());

        auto soft_expired = [&]() -> bool
        {
            if (!control || !control->time_enabled)
                return false;
            return std::chrono::steady_clock::now() >= control->soft_deadline;
        };

        // Time-management helpers:
        //  - Track root PV[0] stability across iterations (last_pv0_change_depth)
        //  - Track root best-move wobble within an iteration (stats.best_move_changes)
        const int base_soft_ms = (control && control->time_enabled)
                                     ? int(std::chrono::duration_cast<std::chrono::milliseconds>(control->soft_deadline - start).count())
                                     : 0;
        const int base_hard_ms = (control && control->time_enabled)
                                     ? int(std::chrono::duration_cast<std::chrono::milliseconds>(control->hard_deadline - start).count())
                                     : 0;

        chess::Move prev_best_move_all = chess::Move(chess::Move::NO_MOVE);
        int last_pv0_change_depth = 0;
        double previous_time_reduction = 1.0;

        auto update_soft_deadline = [&](int completed_depth,
                                        const SearchStats &iter_stats,
                                        const chess::Move iter_best_move,
                                        const RootIterationTelemetry &iter_root_telemetry)
        {
            if (!control || !control->time_enabled)
                return;
            if (base_soft_ms <= 0 || base_hard_ms <= 0)
                return;

            // Track how long the root best move (PV[0]) has stayed the same.
            if (prev_best_move_all != chess::Move::NO_MOVE && iter_best_move != prev_best_move_all)
                last_pv0_change_depth = completed_depth;
            prev_best_move_all = iter_best_move;

            // If the best move is stable for many depths, reduce time; otherwise allow more time.
            const double time_reduction = (last_pv0_change_depth + 4 < completed_depth) ? 1.6857 : 0.9;
            const double reduction = (1.4540 + previous_time_reduction) / (2.1593 * time_reduction);

            // More root best-move flips within this iteration => spend more time.
            double best_move_instability = 0.9929 + 1.8519 * static_cast<double>(iter_stats.best_move_changes);
            best_move_instability = std::clamp(best_move_instability, 0.50, 3.00);

            const int pv_stable_depths = std::max(0, completed_depth - last_pv0_change_depth);
            const RootTimeAllocation root_time =
                root_time_adjustment(completed_depth, pv_stable_depths, iter_stats, iter_root_telemetry);

            double target_ms = static_cast<double>(base_soft_ms) * reduction * best_move_instability;
            target_ms *= root_time.target_multiplier;

            // Cap used time in case of a single legal move (viewer experience + avoid wasting time).
            if (iter_stats.root_branching_factor == 1)
                target_ms = std::min(target_ms, 500.0);
            // Keep this as a moderate adjustment around the initial optimum time.
            const double min_ms = std::max(1.0, static_cast<double>(base_soft_ms) * root_time.min_scale);
            const double max_ms = std::max(min_ms,
                                           std::min(static_cast<double>(base_hard_ms),
                                                    static_cast<double>(base_soft_ms) * root_time.max_scale));
            target_ms = std::clamp(target_ms, min_ms, max_ms);

            control->soft_deadline = start + std::chrono::milliseconds(int(target_ms));
            previous_time_reduction = time_reduction;
        };

        bool have_prev = false;
        Score prev_score = 0;
        int deepest_completed_depth = 0;
        std::vector<RootMove> root_moves;

        // Diagnostics: track how often the root PV first move changes late (depth >= 10).
        chess::Move prev_best_move_ge10 = chess::Move(chess::Move::NO_MOVE);
        int prev_best_depth_ge10 = 0;

        constexpr Score INF = SCORE_INF;
        constexpr Score MATE_BOUND = ::fast_engine::MATE_BOUND;

        int cur_depth = 1;
        for (;;)
        {
            if (!keep_searching_at_max_depth && cur_depth > max_depth)
            {
                break;
            }

            if (control && control->node_limit > 0 && total_stats.nodes >= control->node_limit)
            {
                break;
            }

            // Respect hard deadline at iteration boundaries.
            if (control && control->time_enabled && std::chrono::steady_clock::now() >= control->hard_deadline)
            {
                break;
            }

            // Respect soft deadline at iteration boundaries (keep last completed depth).
            // Always try to complete a couple of iterations before stopping on soft time.
            if (has_best && soft_expired() && cur_depth > 2)
            {
                break;
            }

            // Respect external stop immediately at iteration boundaries (keep last completed depth).
            if (control && control->external_stop &&
                control->external_stop->load(std::memory_order_relaxed))
            {
                break;
            }

            const int depth_to_search = (cur_depth <= max_depth ? cur_depth : max_depth);
            const auto root_tt_seed_entry = tt_.probe(board.hash());
            RootIterationTelemetry iter_root_telemetry{};
            iter_root_telemetry.root_tt_quality = classify_root_tt_quality(root_tt_seed_entry, depth_to_search);

            // Start with full window unless we have a prior quiet score.
            Score alpha = -INF;
            Score beta = INF;

            const bool use_aspiration = have_prev && score_abs(prev_score) < MATE_BOUND;
            Score lower_window = initial_root_aspiration_window(depth_to_search, final_root_telemetry);
            Score upper_window = lower_window;
            if (use_aspiration)
            {
                alpha = prev_score - lower_window;
                beta = prev_score + upper_window;
            }

            chess::Move iter_best_move{};
            Score iter_best_score = 0;

            bool ok = false;
            SearchStats last_stats{};
            bool in_window = false;
            int root_attempts = 0;
            // Widen on fail-low / fail-high
            for (int tries = 0; tries < 5; ++tries)
            {
                SearchStats iter_stats{};
                iter_stats.depth_requested = depth_to_search;
                ++root_attempts;
                if (control)
                    control->nodes_before_search = total_stats.nodes;

                ok = find_best_move(
                    board,
                    depth_to_search,
                    config_,
                    use_quiescence,
                    /*allow_iid=*/true,
                    tt_,
                    &root_moves,
                    iter_stats,
                    iter_best_move,
                    iter_best_score,
                    alpha,
                    beta,
                    control);

                if (iter_stats.stopped)
                {
                    ok = false;
                }

                // Aggregate stats for every attempt (including re-searches)
                total_stats.nodes += iter_stats.nodes;
                total_stats.tt_hits += iter_stats.tt_hits;
                total_stats.tt_misses += iter_stats.tt_misses;
                total_stats.quiet_searched_ge10 += iter_stats.quiet_searched_ge10;
                total_stats.quiet_researched_ge10 += iter_stats.quiet_researched_ge10;
                total_stats.badcap_nodes += iter_stats.badcap_nodes;
                total_stats.badcap_picked += iter_stats.badcap_picked;
                total_stats.badcap_searched += iter_stats.badcap_searched;
                total_stats.badcap_gen_nodes += iter_stats.badcap_gen_nodes;
                total_stats.badcap_generated += iter_stats.badcap_generated;

                total_stats.razor_attempts += iter_stats.razor_attempts;
                total_stats.razor_cutoffs += iter_stats.razor_cutoffs;
                total_stats.probcut_nodes += iter_stats.probcut_nodes;
                total_stats.probcut_candidates += iter_stats.probcut_candidates;
                total_stats.probcut_see_rejects += iter_stats.probcut_see_rejects;
                total_stats.probcut_qs_passes += iter_stats.probcut_qs_passes;
                total_stats.probcut_searches += iter_stats.probcut_searches;
                total_stats.probcut_cutoffs += iter_stats.probcut_cutoffs;
                total_stats.legal_movegen_calls += iter_stats.legal_movegen_calls;
                total_stats.legal_moves_generated += iter_stats.legal_moves_generated;
                total_stats.neural_accumulator.refreshes += iter_stats.neural_accumulator.refreshes;
                total_stats.neural_accumulator.invalid_fallbacks += iter_stats.neural_accumulator.invalid_fallbacks;
                total_stats.neural_accumulator.delta_updates += iter_stats.neural_accumulator.delta_updates;
                total_stats.neural_accumulator.check_failures += iter_stats.neural_accumulator.check_failures;

                total_stats.is_mate = iter_stats.is_mate;
                total_stats.is_draw = iter_stats.is_draw;

                if (total_stats.root_branching_factor == 0)
                {
                    total_stats.root_branching_factor = iter_stats.root_branching_factor;
                }
                total_stats.depth_requested = depth_to_search;

                last_stats = iter_stats;

                if (!ok)
                    break;

                reorder_root_moves(root_moves,
                                   iter_best_move,
                                   probe_root_tt_move(board, tt_),
                                   /*use_last_scores=*/true);

                if (iter_best_score <= alpha)
                {
                    // Fail-low: only widen the failed side. Keep the upper side tight.
                    ++iter_root_telemetry.aspiration_fail_lows;
                    lower_window = widen_root_aspiration_window(lower_window);
                    alpha = (use_aspiration ? prev_score - lower_window : -INF);
                    beta = (use_aspiration ? prev_score + upper_window : INF);
                    continue;
                }

                if (iter_best_score >= beta)
                {
                    // Fail-high: only widen the failed side. Keep the lower side tight.
                    ++iter_root_telemetry.aspiration_fail_highs;
                    upper_window = widen_root_aspiration_window(upper_window);
                    alpha = (use_aspiration ? prev_score - lower_window : -INF);
                    beta = (use_aspiration ? prev_score + upper_window : INF);
                    continue;
                }

                // Inside aspiration window: accept this score as exact.
                in_window = true;
                break;
            }

            // If we exhausted aspiration retries without landing inside the window,
            // force a full-window re-search to avoid accepting a bound as an exact score.
            if (ok && !in_window)
            {
                SearchStats iter_stats{};
                iter_stats.depth_requested = depth_to_search;
                ++root_attempts;
                if (control)
                    control->nodes_before_search = total_stats.nodes;

                alpha = -INF;
                beta = INF;

                ok = find_best_move(
                    board,
                    depth_to_search,
                    config_,
                    use_quiescence,
                    /*allow_iid=*/true,
                    tt_,
                    &root_moves,
                    iter_stats,
                    iter_best_move,
                    iter_best_score,
                    alpha,
                    beta,
                    control);

                if (iter_stats.stopped)
                {
                    ok = false;
                }

                total_stats.nodes += iter_stats.nodes;
                total_stats.tt_hits += iter_stats.tt_hits;
                total_stats.tt_misses += iter_stats.tt_misses;
                total_stats.quiet_searched_ge10 += iter_stats.quiet_searched_ge10;
                total_stats.quiet_researched_ge10 += iter_stats.quiet_researched_ge10;
                total_stats.badcap_nodes += iter_stats.badcap_nodes;
                total_stats.badcap_picked += iter_stats.badcap_picked;
                total_stats.badcap_searched += iter_stats.badcap_searched;
                total_stats.badcap_gen_nodes += iter_stats.badcap_gen_nodes;
                total_stats.badcap_generated += iter_stats.badcap_generated;
                total_stats.razor_attempts += iter_stats.razor_attempts;
                total_stats.razor_cutoffs += iter_stats.razor_cutoffs;
                total_stats.probcut_nodes += iter_stats.probcut_nodes;
                total_stats.probcut_candidates += iter_stats.probcut_candidates;
                total_stats.probcut_see_rejects += iter_stats.probcut_see_rejects;
                total_stats.probcut_qs_passes += iter_stats.probcut_qs_passes;
                total_stats.probcut_searches += iter_stats.probcut_searches;
                total_stats.probcut_cutoffs += iter_stats.probcut_cutoffs;
                total_stats.legal_movegen_calls += iter_stats.legal_movegen_calls;
                total_stats.legal_moves_generated += iter_stats.legal_moves_generated;
                total_stats.neural_accumulator.refreshes += iter_stats.neural_accumulator.refreshes;
                total_stats.neural_accumulator.invalid_fallbacks += iter_stats.neural_accumulator.invalid_fallbacks;
                total_stats.neural_accumulator.delta_updates += iter_stats.neural_accumulator.delta_updates;
                total_stats.neural_accumulator.check_failures += iter_stats.neural_accumulator.check_failures;
                total_stats.is_mate = iter_stats.is_mate;
                total_stats.is_draw = iter_stats.is_draw;

                if (total_stats.root_branching_factor == 0)
                {
                    total_stats.root_branching_factor = iter_stats.root_branching_factor;
                }
                total_stats.depth_requested = depth_to_search;

                last_stats = iter_stats;
                in_window = ok;

                if (ok)
                {
                    reorder_root_moves(root_moves,
                                       iter_best_move,
                                       probe_root_tt_move(board, tt_),
                                       /*use_last_scores=*/true);
                }
            }

            if (!ok)
            {
                // Keep best_move/best_score/has_best from the last completed iteration.
                break;
            }

            iter_root_telemetry.aspiration_retries = std::max(0, root_attempts - 1);
            if (have_prev)
                iter_root_telemetry.score_jump = iter_best_score - prev_score;
            summarize_root_iteration(root_moves, iter_best_move, iter_best_score, iter_root_telemetry);

            commit_root_iteration(root_moves);
            reorder_root_moves(root_moves,
                               iter_best_move,
                               probe_root_tt_move(board, tt_),
                               /*use_last_scores=*/false);

            // Successful search at this depth: remember deepest PV.
            // Diagnostics: count late PV (first move) changes between consecutive completed iterations.
            if (depth_to_search >= 10 && prev_best_depth_ge10 >= 10 && last_stats.has_best_move &&
                prev_best_move_ge10 != chess::Move::NO_MOVE && iter_best_move != prev_best_move_ge10)
            {
                ++total_stats.pv_firstmove_changes_ge10;
                total_stats.pv_last_change_depth = depth_to_search;
            }
            if (depth_to_search >= 10 && last_stats.has_best_move)
            {
                prev_best_move_ge10 = iter_best_move;
                prev_best_depth_ge10 = depth_to_search;
            }

            has_best = last_stats.has_best_move;
            best_move = iter_best_move;
            best_score = iter_best_score;
            deepest_completed_depth = depth_to_search;
            final_root_telemetry = iter_root_telemetry;
            total_aspiration_retries += iter_root_telemetry.aspiration_retries;
            total_aspiration_fail_lows += iter_root_telemetry.aspiration_fail_lows;
            total_aspiration_fail_highs += iter_root_telemetry.aspiration_fail_highs;

            // Update time-management soft deadline from PV stability plus root telemetry.
            if (control && control->time_enabled && last_stats.has_best_move)
                update_soft_deadline(depth_to_search, last_stats, iter_best_move, iter_root_telemetry);

            // Per-iteration callback (info lines in the UCI layer).
            if (on_iter)
            {
                const auto now = std::chrono::steady_clock::now();
                const double elapsed = std::chrono::duration<double>(now - start).count();
                const double nps = (elapsed > 0.0) ? (static_cast<double>(total_stats.nodes) / elapsed) : 0.0;

                IterationInfo ii{};
                ii.depth = depth_to_search;
                ii.score = iter_best_score;
                ii.best_move = iter_best_move;
                ii.has_best_move = last_stats.has_best_move;
                ii.nodes = total_stats.nodes;
                ii.time_seconds = elapsed;
                ii.nps = nps;
                ii.tt_hits = total_stats.tt_hits;
                ii.tt_misses = total_stats.tt_misses;
                ii.is_mate = total_stats.is_mate;
                ii.is_draw = total_stats.is_draw;
                ii.aspiration_retries = iter_root_telemetry.aspiration_retries;
                ii.aspiration_fail_lows = iter_root_telemetry.aspiration_fail_lows;
                ii.aspiration_fail_highs = iter_root_telemetry.aspiration_fail_highs;
                ii.score_jump = iter_root_telemetry.score_jump;
                ii.best_move_gap = iter_root_telemetry.best_move_gap;
                ii.best_move_subtree_share = iter_root_telemetry.best_move_subtree_share;
                ii.root_tt_quality = iter_root_telemetry.root_tt_quality;

                // PV extraction is best-effort (TT collisions / illegal moves are filtered).
                ii.pv_uci = build_pv_uci(board, tt_, iter_best_move, /*max_len=*/16);

                on_iter(ii);
            }

            have_prev = true;
            prev_score = iter_best_score;

            // Respect soft deadline after completing this depth.
            if (has_best && soft_expired())
            {
                break;
            }

            // In infinite/ponder modes we keep searching until externally stopped.
            // If we have already reached our maximum supported depth, avoid repeatedly
            // re-searching the exact same depth (which can spam UCI "info" output and
            // create pathological behavior in some GUIs). Instead, idle until a stop
            // is requested.
            if (keep_searching_at_max_depth && cur_depth >= max_depth)
            {
                if (control && control->external_stop)
                {
                    while (!control->external_stop->load(std::memory_order_relaxed))
                    {
                        std::this_thread::sleep_for(std::chrono::milliseconds(1));
                    }
                }
                break;
            }
            // Next iteration depth
            if (cur_depth < max_depth)
            {
                ++cur_depth;
            }
            else if (!keep_searching_at_max_depth)
            {
                break;
            }
            // else: stay at max_depth and keep searching until externally stopped.
        }

        const auto end = std::chrono::steady_clock::now();
        const double elapsed = std::chrono::duration<double>(end - start).count();
        const double nps = (elapsed > 0.0 ? total_stats.nodes / elapsed : 0.0);

        // --- Fill SearchResult from aggregated stats + deepest PV ---
        result.score = best_score;
        result.best_move = best_move;
        result.has_best_move = has_best;

        result.nodes = total_stats.nodes;
        result.depth_reached = deepest_completed_depth;
        result.depth_requested = total_stats.depth_requested;
        result.nps = nps;
        result.time_seconds = elapsed;

        result.tt_hits = total_stats.tt_hits;
        result.tt_misses = total_stats.tt_misses;
        const auto total_tt_q = total_stats.tt_hits + total_stats.tt_misses;
        result.tt_hit_rate = (total_tt_q > 0)
                                 ? (100.0 * static_cast<double>(total_stats.tt_hits) /
                                    static_cast<double>(total_tt_q))
                                 : 0.0;

        result.is_mate = total_stats.is_mate;
        result.is_draw = total_stats.is_draw;

        // Diagnostics
        result.quiet_searched_ge10 = total_stats.quiet_searched_ge10;
        result.quiet_researched_ge10 = total_stats.quiet_researched_ge10;

        result.badcap_nodes = total_stats.badcap_nodes;
        result.badcap_picked = total_stats.badcap_picked;
        result.badcap_searched = total_stats.badcap_searched;

        result.badcap_gen_nodes = total_stats.badcap_gen_nodes;
        result.badcap_generated = total_stats.badcap_generated;
        result.pv_firstmove_changes_ge10 = total_stats.pv_firstmove_changes_ge10;
        result.pv_last_change_depth = total_stats.pv_last_change_depth;
        result.razor_attempts = total_stats.razor_attempts;
        result.razor_cutoffs = total_stats.razor_cutoffs;
        result.probcut_nodes = total_stats.probcut_nodes;
        result.probcut_candidates = total_stats.probcut_candidates;
        result.probcut_see_rejects = total_stats.probcut_see_rejects;
        result.probcut_qs_passes = total_stats.probcut_qs_passes;
        result.probcut_searches = total_stats.probcut_searches;
        result.probcut_cutoffs = total_stats.probcut_cutoffs;
        result.legal_movegen_calls = total_stats.legal_movegen_calls;
        result.legal_moves_generated = total_stats.legal_moves_generated;
        result.neural_accumulator = total_stats.neural_accumulator;
        result.aspiration_retries_total = total_aspiration_retries;
        result.aspiration_fail_lows_total = total_aspiration_fail_lows;
        result.aspiration_fail_highs_total = total_aspiration_fail_highs;
        result.final_aspiration_retries = final_root_telemetry.aspiration_retries;
        result.final_aspiration_fail_lows = final_root_telemetry.aspiration_fail_lows;
        result.final_aspiration_fail_highs = final_root_telemetry.aspiration_fail_highs;
        result.final_score_jump = final_root_telemetry.score_jump;
        result.final_bestmove_gap = final_root_telemetry.best_move_gap;
        result.final_bestmove_subtree_share = final_root_telemetry.best_move_subtree_share;
        result.final_root_tt_quality = final_root_telemetry.root_tt_quality;

        if (config_.ponder && result.has_best_move)
        {
            chess::Board ponder_board = board;
            ponder_board.makeMove(result.best_move);
            const chess::Move ponder = probe_root_tt_move(ponder_board, tt_);
            if (is_legal_move(ponder_board, ponder))
            {
                result.ponder_move = ponder;
                result.has_ponder_move = true;
            }
        }

        return result.has_best_move;
    }

} // namespace fast_engine
