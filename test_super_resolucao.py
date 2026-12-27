import csv
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

from PIL import Image

import super_resolucao


SCRIPT = Path(__file__).with_name("super_resolucao.py")


class DirectoryProcessingTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.lr = self.root / "lr"
        self.hr = self.root / "hr"
        self.output = self.root / "resultados"
        self.csv_path = self.root / "metricas.csv"
        self.lr.mkdir()
        self.hr.mkdir()

    def image(self, directory, name, size, value):
        Image.new("RGB", size, (value, value, value)).save(directory / name)

    def run_script(self, lr=None, hr=None, output=None, algorithm="nearest", csv_path=None):
        command = [
            sys.executable, str(SCRIPT),
            "--lr", str(lr or self.lr),
            "--hr", str(hr or self.hr),
            "--algorithm", algorithm,
            "--csv", str(csv_path or self.csv_path),
        ]
        if output is not None:
            command.extend(["--output", str(output)])
        return subprocess.run(command, capture_output=True, text=True)

    def read_metrics(self):
        with self.csv_path.open(encoding="utf-8-sig", newline="") as file:
            return list(csv.DictReader(file))

    def test_processes_each_matching_image_and_saves_distinct_results(self):
        self.image(self.lr, "foto.png", (4, 4), 0)
        self.image(self.hr, "foto.png", (8, 8), 10)
        self.image(self.lr, "foto.bmp", (4, 4), 40)
        self.image(self.hr, "foto.bmp", (8, 8), 40)
        (self.lr / "notas.txt").write_text("ignorar")
        (self.lr / "subpasta").mkdir()

        result = self.run_script(output=self.output, algorithm="fft")

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("2 imagem(ns) processada(s), 0 erro(s)", result.stdout)
        self.assertIn("MSE: 100.00000", result.stdout)
        self.assertIn("MSE: 0.00000", result.stdout)
        for name in ("sr_foto.png.png", "sr_foto.bmp.png"):
            with Image.open(self.output / name) as image:
                self.assertEqual(image.size, (8, 8))
        rows = self.read_metrics()
        self.assertEqual(len(rows), 2)
        by_name = {Path(row["lr"]).name: row for row in rows}
        self.assertEqual(set(by_name), {"foto.png", "foto.bmp"})
        self.assertEqual(by_name["foto.png"]["hr"], str((self.hr / "foto.png").resolve()))
        self.assertEqual(by_name["foto.png"]["algoritmo"], "fft")
        self.assertGreaterEqual(float(by_name["foto.png"]["tempo_segundos"]), 0)
        self.assertEqual(float(by_name["foto.png"]["mse"]), 100)
        self.assertEqual(float(by_name["foto.png"]["mae"]), 10)
        self.assertGreater(float(by_name["foto.png"]["psnr"]), 0)
        self.assertTrue(by_name["foto.png"]["ssim"])
        self.assertEqual(by_name["foto.bmp"]["psnr"], "inf")

    def test_missing_and_invalid_references_do_not_stop_other_images(self):
        for name in ("ausente.png", "invalida.png", "valida.png"):
            self.image(self.lr, name, (4, 4), 0)
        self.image(self.hr, "invalida.png", (8, 4), 0)
        self.image(self.hr, "valida.png", (8, 8), 0)

        result = self.run_script(output=self.output)

        self.assertEqual(result.returncode, 2)
        self.assertIn("ERRO em ausente.png", result.stderr)
        self.assertIn("ERRO em invalida.png", result.stderr)
        self.assertIn("1 imagem(ns) processada(s), 2 erro(s)", result.stdout)
        self.assertTrue((self.output / "sr_valida.png.png").is_file())
        self.assertEqual([Path(row["lr"]).name for row in self.read_metrics()], ["valida.png"])

    def test_append_results_and_keep_small_image_ssim_empty(self):
        self.image(self.lr, "foto,1.png", (2, 2), 0)
        self.image(self.hr, "foto,1.png", (4, 4), 10)

        for algorithm in ("nearest", "fft"):
            result = self.run_script(algorithm=algorithm)
            self.assertEqual(result.returncode, 0, result.stderr)

        rows = self.read_metrics()
        self.assertEqual([row["algoritmo"] for row in rows], ["nearest", "fft"])
        self.assertEqual(Path(rows[0]["lr"]).name, "foto,1.png")
        self.assertEqual(rows[0]["ssim"], "")

    def test_creates_default_csv_in_current_directory(self):
        self.image(self.lr, "foto.png", (4, 4), 0)
        self.image(self.hr, "foto.png", (8, 8), 0)
        result = subprocess.run(
            [sys.executable, str(SCRIPT), "--lr", str(self.lr), "--hr", str(self.hr)],
            capture_output=True, text=True, cwd=self.root,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(len(self.read_metrics()), 1)

    def test_incompatible_csv_and_image_path_are_not_overwritten(self):
        self.image(self.lr, "foto.png", (4, 4), 0)
        self.image(self.hr, "foto.png", (8, 8), 0)
        self.csv_path.write_text("outro,cabecalho\n", encoding="utf-8")
        result = self.run_script()
        self.assertEqual(result.returncode, 2)
        self.assertIn("Cabecalho de CSV incompativel", result.stderr)
        self.assertEqual(self.csv_path.read_text(encoding="utf-8"), "outro,cabecalho\n")

        image_path = self.lr / "foto.png"
        original = image_path.read_bytes()
        result = self.run_script(csv_path=image_path)
        self.assertEqual(result.returncode, 2)
        self.assertIn("extensao .csv", result.stderr)
        self.assertEqual(image_path.read_bytes(), original)

    def test_empty_folder_mixed_inputs_and_input_output_are_rejected(self):
        empty_result = self.run_script()
        self.assertEqual(empty_result.returncode, 2)
        self.assertIn("Nenhuma imagem", empty_result.stderr)

        self.image(self.lr, "foto.png", (4, 4), 0)
        self.image(self.hr, "foto.png", (8, 8), 0)
        mixed_result = self.run_script(hr=self.hr / "foto.png")
        self.assertEqual(mixed_result.returncode, 2)
        self.assertIn("ambas pastas ou ambos arquivos", mixed_result.stderr)
        output_result = self.run_script(output=self.lr)
        self.assertEqual(output_result.returncode, 2)
        self.assertIn("pasta de saida deve ser diferente", output_result.stderr)

    def test_individual_file_mode_still_saves_and_opens_gui(self):
        self.image(self.lr, "baixa.png", (4, 4), 0)
        self.image(self.hr, "alta.png", (8, 8), 10)
        output = self.root / "individual.png"
        args = [
            str(SCRIPT), "--lr", str(self.lr / "baixa.png"),
            "--hr", str(self.hr / "alta.png"), "--algorithm", "nearest",
            "--output", str(output), "--csv", str(self.csv_path),
        ]
        with mock.patch.dict(os.environ, {"SDL_VIDEODRIVER": "dummy"}):
            with mock.patch.object(sys, "argv", args):
                with mock.patch.object(
                    super_resolucao.pygame.event, "get",
                    return_value=[
                        super_resolucao.pygame.event.Event(
                            super_resolucao.pygame.KEYDOWN, key=super_resolucao.pygame.K_a
                        ),
                        super_resolucao.pygame.event.Event(super_resolucao.pygame.QUIT),
                    ],
                ):
                    self.assertIsNone(super_resolucao.main())
        with Image.open(output) as image:
            self.assertEqual(image.size, (8, 8))
        self.assertEqual([row["algoritmo"] for row in self.read_metrics()], ["nearest", "pocs-classico"])

    def test_no_gui_saves_individual_result_and_metrics(self):
        self.image(self.lr, "baixa.png", (4, 4), 0)
        self.image(self.hr, "alta.png", (8, 8), 10)
        output = self.root / "individual.png"
        args = [
            str(SCRIPT), "--lr", str(self.lr / "baixa.png"),
            "--hr", str(self.hr / "alta.png"), "--algorithm", "nearest",
            "--output", str(output), "--csv", str(self.csv_path), "--no-gui",
        ]
        with mock.patch.object(sys, "argv", args), mock.patch.object(super_resolucao.pygame, "init") as init:
            self.assertIsNone(super_resolucao.main())
        init.assert_not_called()
        with Image.open(output) as image:
            self.assertEqual(image.size, (8, 8))
        rows = self.read_metrics()
        self.assertEqual(len(rows), 1)
        self.assertEqual(float(rows[0]["mse"]), 100)

    def test_no_gui_with_directories_processes_all_images(self):
        for name in ("uma.png", "outra.png"):
            self.image(self.lr, name, (4, 4), 0)
            self.image(self.hr, name, (8, 8), 10)
        args = [
            str(SCRIPT), "--lr", str(self.lr), "--hr", str(self.hr),
            "--algorithm", "nearest", "--csv", str(self.csv_path), "--no-gui",
        ]
        with mock.patch.object(sys, "argv", args), mock.patch.object(super_resolucao.pygame, "init") as init:
            self.assertEqual(super_resolucao.main(), 0)
        init.assert_not_called()
        self.assertEqual(len(self.read_metrics()), 2)


if __name__ == "__main__":
    unittest.main()
