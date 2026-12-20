# Changelog

## 0.3.0

`TurnDetector(reactions=True)` with `detector.listen_to(session)`: the `backchannel` event also says which reaction fits (`data["reaction"]`), chosen from the transcript by Euphon Backchannel-R, in 98 languages. Optional: `pip install "livekit-plugins-euphon-vad-r[reactions]"`. Nothing changes without it.

## 0.2.0

`TurnDetector` emits `backchannel` when a short reaction from the agent fits.

## 0.1.0

First version: `VAD` and `TurnDetector`. Model: Euphon VAD-R 1.1.1.
