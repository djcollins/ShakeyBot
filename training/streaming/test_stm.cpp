// Exercise real search stack, pre-rounding kernels and transactional loads.
#include "../../src/search.cpp"
#include <cassert>
#include <iostream>

using namespace fast_engine;

using Board = chess::Board;
void kernels();
void fallback(EngineConfig);
void check_raw(const Board &, const NeuralAccumulator &, int);

Score fallback_search(const Board &board, const EngineConfig &cfg, int phase)
{
    SearchStats stats{};
    search_stack[0].phase_units_remaining = phase;
    return eval_stm_no_game_over_at_ply(board,cfg,0,stats);
}

static void check_node(const Board &board, const EngineConfig &cfg, int ply,
                       SearchStats &stats, int raw, int tempo)
{
    const int white = board.sideToMove() == chess::Color::WHITE ? raw : -raw;
    clear_eval_cache();
    const auto before = stats.neural_accumulator.delta_updates;
    assert(eval_stm_no_game_over_at_ply(board, cfg, ply, stats) == raw + tempo);
    if (ply) assert(stats.neural_accumulator.delta_updates == before + 1);
    auto &acc = neural_accumulator_stack[ply];
    assert(neural_accumulator_matches(board, cfg, acc));
    check_raw(board,acc,white);
    NeuralAccumulator fresh;
    refresh_neural_accumulator_for_config(board, cfg, fresh);
    assert(acc.storage.halfkp_quant_pre_activation == fresh.storage.halfkp_quant_pre_activation);
    Score cached;
    assert(probe_eval_cache(board, cfg, cached) && cached == white);
    assert(eval_stm_no_game_over_at_ply(board, cfg, ply, stats) == raw + tempo);
    for (auto backend : {EvalBackend::NeuralHalfkp, EvalBackend::NeuralHalfkpQuant,
                         EvalBackend::NeuralHalfkpQuantAccum})
    {
        auto local = cfg;
        local.eval_backend = backend;
        assert(evaluate_white_pov_with_config(board, local) == white);
        assert(evaluate_for_side_to_move_with_config(board, local) == raw + tempo);
        local.tempo_bonus_cp = 0;
        assert(evaluate_for_side_to_move_with_config(board, local) == raw);
    }
}

static void cached_null(const EngineConfig &cfg)
{
    Board board;
    SearchStats stats{};
    reset_search_heuristics();
    clear_eval_cache();
    search_stack[0].phase_units_remaining = 24;
    refresh_neural_accumulator_for_config(board, cfg, neural_accumulator_stack[0]);
    const auto parent = board.hash();
    const Score prior = evaluate_white_pov_with_config(board, cfg);
    search_make_null_move(board, 0, stats, cfg);
    assert(parent != board.hash());
    Score hit;
    assert(!probe_eval_cache(board, cfg, hit));
    assert(evaluate_white_pov_with_config(board, cfg) == -prior && prior != 0);
    assert(eval_stm_no_game_over_at_ply(board, cfg, 1, stats) == prior + 6);
    assert(stats.neural_accumulator.delta_updates == 0);
    const auto move = chess::uci::uciToMove(board, "e7e5");
    search_make_move(board, move, 1, stats, cfg);
    assert(neural_accumulator_matches(chess::Board(
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR b KQkq - 1 1"), cfg, neural_accumulator_stack[1]));
    assert(neural_accumulator_stack[1].storage.halfkp_quant_pre_activation ==
           neural_accumulator_stack[0].storage.halfkp_quant_pre_activation);
    const auto grandchild = eval_stm_no_game_over_at_ply(board, cfg, 2, stats);
    check_raw(board, neural_accumulator_stack[2], grandchild-6);
    assert(stats.neural_accumulator.delta_updates == 2 && !stats.neural_accumulator.invalid_fallbacks);
    search_unmake_move(board, move, 1, cfg);
    search_unmake_null_move(board);
    assert(board.hash() == parent && evaluate_white_pov_with_config(board,cfg) == prior);
}

int main(int argc, char **argv)
{
    assert(argc >= 5);
    kernels();
    std::string error;
    EngineConfig cfg;
    cfg.eval_backend = EvalBackend::NeuralHalfkpQuantAccum;
    cfg.neural_accumulator_check = true;
    assert(load_neural_halfkp_model(argv[1], error));
    TranspositionTable tt(4096);
    Board root;
    NeuralAccumulator acc;
    for (int file : {2,3,2,2})
    {
        assert(load_neural_halfkp_quant_model(argv[file],error));
        prepare_search_evaluation(cfg,tt);
        assert(!tt.probe(root.hash()) && !neural_accumulator_matches(root,cfg,acc));
        NeuralAccumulator stale;
        copy_neural_accumulator_for_config(acc,cfg,stale);
        assert(!stale.valid);
        refresh_neural_accumulator_for_config(root,cfg,acc);
        assert(neural_accumulator_matches(root,cfg,acc));
        tt.store(TTEntry(root.hash(),4,TT_EXACT,1234,51));
        assert(tt.probe(root.hash()));
    }
    for (int file=4; file<argc; ++file)
    {
        assert(!load_neural_halfkp_quant_model(argv[file],error));
        assert(!error.empty() && neural_accumulator_matches(root,cfg,acc));
        assert(!load_neural_halfkp_model(argv[file],error));
    }
    auto changed = cfg;
    changed.tempo_bonus_cp = 0;
    prepare_search_evaluation(changed,tt);
    assert(!tt.probe(root.hash()));
    cached_null(cfg);
    fallback(cfg);
    int raw, next, phase, tempo, next_tempo, count = 0;
    std::string fen, uci;
    while (std::cin >> raw >> next >> phase >> tempo >> next_tempo >> uci)
    {
        std::getline(std::cin >> std::ws,fen);
        Board board(fen);
        SearchStats stats{};
        reset_search_heuristics();
        search_stack[0].phase_units_remaining = phase;
        refresh_neural_accumulator_for_config(board,cfg,neural_accumulator_stack[0]);
        check_node(board,cfg,0,stats,raw,tempo);
        const auto key = board.hash();
        if (uci == "null")
        {
            search_make_null_move(board,0,stats,cfg);
            check_node(board,cfg,1,stats,next,next_tempo);
            search_unmake_null_move(board);
        }
        else
        {
            const auto move = chess::uci::uciToMove(board,uci);
            NeuralAccumulator eager;
            assert(update_neural_accumulator_for_move(neural_accumulator_stack[0],board,move,cfg,eager));
            search_make_move(board,move,0,stats,cfg);
            check_node(board,cfg,1,stats,next,next_tempo);
            assert(eager.storage.halfkp_quant_pre_activation ==
                   neural_accumulator_stack[1].storage.halfkp_quant_pre_activation);
            search_unmake_move(board,move,0,cfg);
        }
        assert(board.hash()==key && !stats.neural_accumulator.check_failures);
        check_node(board,cfg,0,stats,raw,tempo);
        ++count;
    }
    assert(count>=40);
    unload_neural_halfkp_quant_model();
    assert(!neural_accumulator_matches(root,cfg,acc));
    std::cout << count << " make/unmake checks passed";
    std::cout << '\n';
}
