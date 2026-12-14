"""Generate a 48-second synthetic WAV for the desktop analyzer."""

import argparse
import math
from array import array
from pathlib import Path
import sys
import wave


def write_demo(path: Path) -> None:
    sample_rate = 22_050
    samples = array("h")
    for index in range(48 * sample_rate):
        time = index / sample_rate
        beats = time * 2.4 if time < 25 else 60 + (time - 25) * 2.6
        beat_phase = beats % 1
        kick = math.exp(-18 * beat_phase) * math.sin(math.tau * 62 * time)
        offbeat = math.exp(-55 * ((beats + 0.5) % 1)) * math.sin(math.tau * 1840 * time)
        chord = sum(math.sin(math.tau * frequency * time) for frequency in (130.81, 164.81, 196.00))
        sample = 0.60 * kick + 0.10 * offbeat + 0.045 * chord
        samples.append(round(32767 * sample))

    if sys.byteorder != "little":
        samples.byteswap()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as output, wave.open(output, "wb") as audio:
        audio.setparams((1, 2, sample_rate, 0, "NONE", "not compressed"))
        audio.writeframes(samples.tobytes())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, nargs="?", default=Path("demo-output/synthetic-mix.wav"))
    args = parser.parse_args()
    try:
        write_demo(args.output)
    except FileExistsError:
        parser.exit(1, f"Output already exists: {args.output}\n")
    print(args.output.resolve())


if __name__ == "__main__":
    main()
