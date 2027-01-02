// Check float or quantised HalfKP at both public engine boundaries.
#include "fast_engine/evaluation.hpp"
#include <iostream>
#include <string>
int main(int argc, char** argv) {
    using namespace fast_engine;
    std::string error,fen;
    const bool quant=argc==3 && std::string(argv[2])=="--quant";
    if ((!quant && argc!=2) ||
        !(quant ? load_neural_halfkp_quant_model(argv[1],error) : load_neural_halfkp_model(argv[1],error))) {
        std::cerr<<error<<"\n";
        return 1;
    }
    EngineConfig cfg;
    cfg.eval_backend=quant ? EvalBackend::NeuralHalfkpQuant : EvalBackend::NeuralHalfkp;
    cfg.neural_endgame_fallback=false;
    cfg.neural_pawn_only_fallback=false;
    auto accum_cfg=cfg;
    accum_cfg.eval_backend=EvalBackend::NeuralHalfkpQuantAccum;
    while(std::getline(std::cin,fen)) {
        chess::Board board;
        if(!board.setFen(fen)) return 2;
        clear_eval_cache();
        auto white=evaluate_white_pov_with_config(board,cfg);
        auto stm=evaluate_for_side_to_move_with_config(board,cfg);
        auto tempo=tempo_bonus_for_side_to_move(board,cfg);
        if(stm!=tempo+(board.sideToMove()==chess::Color::WHITE?white:-white)) return 3;
        if(quant) {
            NeuralAccumulator accum;
            refresh_neural_accumulator_for_config(board,accum_cfg,accum);
            clear_eval_cache();
            if(!neural_accumulator_matches(board,accum_cfg,accum) ||
               evaluate_white_pov_with_accumulator(board,accum_cfg,&accum)!=white) return 4;
        }
        std::cout<<white<<" "<<stm<<" "<<tempo<<"\n";
    }
}
