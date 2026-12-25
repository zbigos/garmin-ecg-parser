# garmin-ecg-parser

Turn a Garmin Connect ECG report (PDF) into a CSV and a matplotlib plot.
The waveform is stored in the PDF as vector paths, so it is read directly,
with no image tracing.

**Before:** the report PDF ([mock sample](sample/mock_ecg.pdf))

[![Mock ECG report](sample/mock_report.png)](sample/mock_ecg.pdf)

**After:** the parsed recording

![Parsed mock recording](sample/mock_ecg.png)

## Usage

```sh
pip install -r requirements.txt
python garmin_ecg.py recording.pdf --csv ecg.csv --png ecg.png [--show]
```

The CSV has two columns, `time_s` and `mv`.

## Sample data

Everything in `sample/` is **mock data**: the waveform and heart rate are
synthetic, not a real recording or medical record, and personal and watch
details read `[redacted]`. To regenerate it:

```sh
python make_mock.py sample/mock_ecg.pdf
python garmin_ecg.py sample/mock_ecg.pdf --csv sample/mock_ecg.csv --png sample/mock_ecg.png
pdftoppm -r 110 -png -singlefile sample/mock_ecg.pdf sample/mock_report
```

## Limitations

- The PDF draws the trace at 128 Hz, even though its footer may quote a higher
  sample rate.
- Data starts at 0.5 s, after the space taken by the calibration pulse.
- The trace is centred on its median, so absolute DC level is not preserved.
- Tied to one report layout; a different template may not parse.
- Not a medical tool. Do not use it for diagnosis.

`.gitignore` excludes PDFs, CSVs and PNGs outside `sample/`, to help keep real
recordings out of the repository.
