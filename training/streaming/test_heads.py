"""C1 routing, training, text formats and compiled evaluator tests."""
from pathlib import Path
import subprocess
import tempfile
import unittest

import chess
import numpy as np

from training import halfkp_train as hp
from . import comparison
from .common import FACTORISATION, uses_factorisation
from .model import Model
from .source import DTYPE
from .verify import reference, verification_fens


def positions():
    board = chess.Board()
    board.castling_rights = 0
    # Remove all back rank pieces before pawns, keeping the kings shielded.
    yield board.copy(), "null"
    for file in "ahcbfgd":
        for rank in "18":
            board.remove_piece_at(chess.parse_square(file+rank))
            yield board.copy(), "null"
    for file in "abcdefgh":
        for rank in "27":
            board.remove_piece_at(chess.parse_square(file+rank))
            yield board.copy(), "null"
    for fen, move in (
        ("4k3/ppp5/8/3p4/4P3/8/PP6/4K3 w - - 0 1", "e4d5"),
        ("4k3/ppp1pppp/8/3p4/4P3/8/PPP2PPP/4K3 w - - 0 1", "e4d5"),
        ("rn2k1nr/ppp1pppp/8/3p4/4P3/8/PPP2PPP/RN2K1NR w - - 0 1", "e4d5"),
        ("4k3/ppp5/8/3pP3/8/8/PP6/4K3 w - d6 0 2", "e5d6"),
        ("1r2k3/P3pp2/8/8/8/8/5PPP/4K3 w - - 0 1", "a7b8q"),
        ("1r2k3/P3pp2/8/8/8/8/5PPP/4K3 w - - 0 1", "a7a8n"),
        ("4k3/ppp5/8/8/8/8/PP1p3P/4K3 w - - 0 1", "e1d2"),
        ("4k3/ppp5/8/8/8/8/PPP5/4K2R w K - 0 1", "e1g1"),
    ):
        yield chess.Board(fen), move


def example_params():
    return dict(w1=((np.arange(hp.FEATURE_COUNT, dtype=np.float32) % 19 - 9)/4096)[:, None],
                b1=np.array([.25], np.float32),
                w2=np.array([[.125, -.25], [.25, .125], [-.125, .25], [.5, .25]], np.float32),
                b2=np.array([0., .125, -.25, .25], np.float32), output_scale_cp=1200.)


class MaterialHeads(unittest.TestCase):
    def test_all_counts(self):
        arrays = [hp.encode_fen_halfkp(board.fen()) for board, _ in positions()]
        i, m, s = map(np.array, zip(*arrays))
        np.testing.assert_array_equal(hp.piece_counts(m)[:31], np.arange(32, 1, -1))
        np.testing.assert_array_equal(hp.material_head_indices(m)[:31], [3]*8+[2]*8+[1]*8+[0]*7)
        p = example_params()
        pred = hp.predict_numpy(p, i, m, s)
        np.testing.assert_array_equal(pred, hp.predict_numpy(p, i, m, 1-s))
        np.testing.assert_array_equal(pred, reference(dict(p, psqt=np.zeros((640,1),np.float32)), i, m, s))
        m[0, 1, 0] = False
        with self.assertRaises(ValueError):
            hp.material_head_indices(m)
        with self.assertRaises(ValueError):
            uses_factorisation(dict(version=4, factorisation=FACTORISATION, output_heads=4,
                                   head_mapping="unknown"))

    def test_comparison_and_sampling(self):
        rows = np.zeros(8, DTYPE)
        fens = []
        for k, (board, _) in enumerate(positions()):
            if 32-k in (2, 8, 9, 16, 17, 24, 25, 32):
                row = rows[len(fens)]
                row["i"], row["m"], row["s"] = hp.encode_fen_halfkp(board.fen())
                fens.append(board.fen())
            if len(fens) == 8:
                break
        sample = verification_fens(("".join(f+",0.0\n" for f in fens)*200).encode(), True)
        self.assertEqual(len(sample), 524)
        counts = [len(chess.Board(f).piece_map()) for f in sample]
        self.assertEqual(counts[-12:], [8,8,9,9,16,16,17,17,24,24,25,25])
        rows["y"] = np.array([-301,-300,-101,-100,100,101,300,301])/1200
        rows["s"][::2] = 0
        scores = np.tile([.125, .25, .375, .5], (8,1))
        stats = comparison.empty("test")
        pred = comparison.update(stats, rows, scores, rows["y"])
        expected = np.array([.5,.5,.375,.375,.25,.25,.125,.125])
        np.testing.assert_array_equal(pred, expected)
        result = comparison.summary(stats, 8, abs(expected-rows["y"]).mean()*1200, 0.)
        self.assertEqual([b["rows"] for b in result["target_cp"].values()], [1,2,2,2,1])
        for boundary in result["boundaries"].values():
            self.assertEqual(boundary, dict(rows=2, mean_abs_cp=150., max_abs_cp=150.))

    def test_initial_and_masked_gradient(self):
        import jax
        import jax.numpy as jnp
        args = (jax, jnp, 1, 16, 0, 0, "materialized")
        base, plain = hp.build_halfkp_model(*args)
        params, forward = hp.build_halfkp_model(*args, material_heads=True)
        for key, value in params.items():
            np.testing.assert_array_equal(value, np.broadcast_to(base[key], value.shape))
        i, m, s = map(jnp.array, zip(*(hp.encode_fen_halfkp(b.fen()) for b, _ in positions())))
        with jax.default_matmul_precision("highest"):
            np.testing.assert_allclose(forward(params, i, m, s), plain(base, i, m, s), atol=1e-6)
        # One real example in head 2, remaining rows in other heads masked out.
        loss = lambda p: jnp.where(jnp.arange(len(i)) == 11, forward(p, i, m, s), 0.).sum()
        grad = jax.grad(loss)(params)
        np.testing.assert_array_equal(grad["b2"], [0,0,1,0])
        np.testing.assert_array_equal(np.any(grad["w2"] != 0, axis=1), [False, False, True, False])
        cfg = dict(version=4, factorisation=FACTORISATION, output_heads=4, head_mapping=hp.HEAD_MAPPING,
                   batch=8, hidden=8, seed=1, lr=.001, weight_decay=1e-5, huber=.1)
        model = Model(cfg)
        rows = np.zeros(1, DTYPE)
        rows["m"] = np.array(m[11])
        rows["i"] = np.array(i[11])
        rows["y"] = 1.
        model.train(rows, np.arange(1), True)
        np.testing.assert_array_equal(model.trained_per_head, [0,0,1,0])
        np.testing.assert_array_equal(model.params["b2"] != 0, [False,False,True,False])
        rows["m"][0, 1, 0] = 0
        with self.assertRaisesRegex(ValueError, "masks"):
            model.train(rows, np.arange(1), True)

    def test_formats_and_kernels(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            p = example_params()
            paths = [root/"float", root/"quant", root/"control"]
            hp.export_model(p, paths[0])
            model = hp.load_exported_model(paths[0])
            for name in p:
                np.testing.assert_array_equal(p[name], model[name])
            q = hp.quantize_exported_model(model, 4096, 16384)
            hp.export_quantized_model(q, paths[1])
            control = dict(p, w2=np.zeros(2, np.float32), b2=np.float32(.5))
            hp.export_quantized_model(hp.quantize_exported_model(control,4096,16384), paths[2])
            for change in (dict(b1=[1e8]), dict(b2=[1e15]*4), dict(w2=[[1.]*2]*3),
                           dict(output_scale_cp=100), dict(w2=[[5.,0.]]*4)):
                with self.assertRaises(ValueError):
                    hp.quantize_exported_model(dict(model, **change),4096,16384)
            text = paths[1].read_text()
            for idx, (before, after) in enumerate((
                ("HEADS_QUANT_V1","HEADS_QUANT_V2"), ("4 pieces-8-v1","3 pieces-8-v1"),
                ("4 pieces-8-v1","4 pieces-8-v2"), ("output_scale_cp 1200","output_scale_cp 100"),
                ("activation_scale 4096","activation_scale 32769"), ("output_weight_scale 16384","output_weight_scale 0"),
                ("b1_i32\n1024","b1_i32\n2147483647"), ("b2_i64\n0","b2_i64\n9223372036854775807"),
            )):
                self.assertIn(before, text)
                bad = root/f"bad-{idx}"
                bad.write_text(text.replace(before, after))
                paths.append(bad)
            bad = root/"truncated"
            bad.write_text(text.rsplit(" ",1)[0])
            paths.append(bad)
            paths[0].with_suffix(".bad").write_text(paths[0].read_text().replace("pieces-8-v1","invalid"))
            with self.assertRaises(ValueError):
                hp.load_exported_model(paths[0].with_suffix(".bad"))

            def score(board):
                i,m,s = (np.array([v]) for v in hp.encode_fen_halfkp(board.fen()))
                return int(hp.predict_quantized_cp(q,i,m,s)[0])

            cases = []
            for board, move in positions():
                self.assertTrue(board.is_valid(), board.fen())
                child = board.copy()
                if move == "null":
                    child.push(chess.Move.null())
                else:
                    child.push_uci(move)
                cases.append(f"{len(board.piece_map())} {len(child.piece_map())} "
                             f"{score(board)} {score(child)} {move} {board.fen()}")
            repo = Path(__file__).resolve().parents[2]
            exe = root/"kernels"
            for flags in ([], ["-DSHAKEYBOT_ENABLE_AVX2_DISPATCH=1","-DSHAKEYBOT_ENABLE_AVX512_DISPATCH=1"]):
                subprocess.run(["g++","-std=c++20","-O2","-Iexternal","-Iinclude",*flags,
                                "training/streaming/test_heads.cpp","src/config.cpp","src/path_utils.cpp",
                                "-pthread","-o",exe], cwd=repo, check=True)
                subprocess.run([exe,*paths],input="\n".join(cases)+"\n",text=True,check=True)
