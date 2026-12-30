#include "../../src/evaluation.cpp"
#include <cassert>
#include <iostream>
using namespace fast_engine;

void kernels()
{
#if SHAKEYBOT_HAS_AVX2_KERNELS
    std::cout << "AVX2 " << neural_cpu_supports_avx2() << '\n';
#endif
#if SHAKEYBOT_HAS_AVX512_KERNELS
    std::cout << "AVX512 " << neural_cpu_supports_avx512() << '\n';
#endif
    NeuralHalfkpQuantModel model;
    model.hidden_size = 512;
    model.w2.resize(1024);
    model.b2 = -12345;
    std::array<std::array<std::int32_t, NEURAL_SIMPLE_MAX_HIDDEN>, 2> hidden{};
    for (int qa : {1, 6736, 32768})
    {
        model.activation_scale = qa;
        for (int i = 0; i < 1024; ++i)
        {
            hidden[i / 512][i % 512] = i % 3 == 0 ? -1 : i % 3 == 1 ? qa + 1 : i;
            model.w2[i] = i % 5 ? -32768 : 32767;
        }
        for (int first : {0, 1})
        {
            std::int64_t exact = model.b2;
            for (int i = 0; i < 1024; ++i)
                exact += std::int64_t{model.w2[i]} *
                         std::clamp(hidden[(i/512)^first][i%512], 0, qa);
            assert(halfkp_quant_output_from_hidden(model, hidden, first) == exact);
        }
    }
    model.activation_scale = 100;
    model.output_weight_scale = 24;
    model.output_scale_cp = 1200;
    for (int sign : {-1, 1})
    {
        assert(halfkp_quant_output_to_cp(model, sign) == sign);
        assert(halfkp_quant_output_to_cp(model, sign * (1LL << 62)) == sign * 30000);
        assert(halfkp_float_output_to_cp(sign * .5f, 1.f) == sign);
    }
}

Score fallback_search(const Board &, const EngineConfig &, int);
void fallback(EngineConfig cfg)
{
    cfg.neural_endgame_fallback = true;
    cfg.neural_endgame_material_limit = 12;
    cfg.neural_pawn_only_fallback = true;
    for (const auto fen : {"8/8/8/2k5/8/2K5/4P3/8 b - - 0 1",
                           "8/8/8/2k5/8/2K5/4P2R/8 b - - 0 1"})
    {
        Board board(fen);
        int exact;
        const bool kpk = probe_kpk_exact_eval_white_pov(board, exact);
        assert(kpk == (board.occ().count() == 3));
        const auto target = kpk ? exact : evaluate_hce_white_pov_uncached(board, cfg);
        cfg.tempo_bonus_cp = 24;
        clear_eval_cache();
        assert(fallback_search(board,cfg,kpk ? 0 : 2) == -target + (kpk ? 0 : 2));
        assert(evaluate_white_pov_with_config(board,cfg) == target);
        assert(evaluate_for_side_to_move_with_config(board,cfg) == -target + (kpk ? 0 : 2));
    }
}

void check_raw(const Board &board, const NeuralAccumulator &acc, int white)
{
    assert(evaluate_neural_halfkp_quant_accumulator_white_pov(board, acc) == white);
    assert(evaluate_neural_halfkp_quant_white_pov(board) == white);
    assert(evaluate_neural_halfkp_white_pov(board) == white);
}
