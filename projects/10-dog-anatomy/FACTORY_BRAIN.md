# What the dog already does: the factory brain

How Luwu's own software turns a spoken sentence, a phone tap or a "trick" into moving servos, and where our own code can plug in.

Everything here was **read from Luwu's published source**, and the numbers were computed from its formulas by `experiments/brain/trace.py`. None of it has been checked on the real dog, whose software may be a different version. Paths are relative to [luwu_os](https://github.com/LuwuDynamics/luwu_os) `dc8f785` (v2.1.0) and [xgodog_firmware](https://github.com/LuwuDynamics/xgodog_firmware) `546eae5`.

## Two computers

| | runs | decides |
|---|---|---|
| **Raspberry Pi CM5** (Linux) | screen, camera, microphone, AI apps, Wi-Fi | *what* to do |
| **ESP32** (the firmware) | 19 servos, IMU, battery, Bluetooth | *how* every leg moves to do it |

They are joined by one serial wire (`/dev/ttyAMA5` or `/dev/ttyAMA0`, 115200 baud, `libs/xgolib/xgolib/__init__.py:14`). The language model never moves a leg. It picks a function; the ESP32 does the walking.

## One spoken command, step by step

"小陆同学" or "Hi Luka", then "turn left 90 degrees":

| # | step | where | runs on | source |
|---|---|---|---|---|
| 1 | wake word, a small ONNX model | on the dog | CM5 | `apps/ai/wakeword_manager.py:25-28` |
| 2 | speech to text, `qwen3-asr-flash-realtime` | cloud (Aliyun) | | `apps/ai/asr_manager.py:43-47` |
| 3 | language model picks a function; up to 5 rounds of calls | cloud (Aliyun) | | `apps/ai/llm_manager.py:360-383` |
| 4 | the function runs: `turn(18)`, wait `90 / 30` s, `reset()` | on the dog | CM5 | `apps/ai/robot_tools.py:1251-1269` |
| 5 | one 9-byte message: `55 00 09 00 32 96 2E 00 AA` | serial wire | | `libs/xgolib/xgolib/xgolib_dog.py:230` |
| 6 | gait and leg angles | on the dog | ESP32 | firmware |
| 7 | spoken reply, `qwen3-tts-flash-realtime` | cloud (Aliyun) | | `apps/ai/config.json:104` |

**Qwen or DeepSeek?** Both, through the same Aliyun account. The shipped `config.json:94` asks for `deepseek-v4-flash`; the fallback `config_default.json:63` asks for `qwen3.6-plus`. Speech in both directions is Qwen. Presets for OpenAI, Google and Doubao are there too. The config page is served by the dog on port 5000.

So your voice leaves the house after the wake word, and steps 2, 3 and 7 stop working without internet.

## What the voice AI can ask for

The four-legged robot's functions are in `apps/ai/robot_tools.py:152-588`. The useful ones:

| function | does |
|---|---|
| `xgo_move`, `xgo_turn` | walk or turn at one fixed speed for some seconds, then reset |
| `xgo_action` | play one built-in trick |
| `xgo_attitude`, `xgo_periodic_tran`, `xgo_periodic_rot` | lean, sway |
| `xgo_arm_control` | arm and gripper |
| `xgo_leg`, `xgo_motor` | one foot position, one servo angle |
| `xgo_read_imu`, `xgo_battery` | tilt, charge |
| `xgo_photo_understand`, `xgo_find_person`, `xgo_find_ball`, `xgo_catch_ball` | camera |

There is **no wheel function and no getting-up-after-a-fall function**. The firmware has wheel registers; the voice AI just is not told about them.

## Tricks

A trick is one byte, an action ID that the ESP32 plays by itself (`docs/api_en.md` section 5.3): lie down 1, stand 2, crawl 3, sit 12, wave 13, stretch 14, push-up 21, arm dance 27, grasps 128 to 132, stop 255. Nothing in the list recovers from a fall.

The voice AI also offers IDs 5 ("step in place") and 144 ("climb stairs"). The firmware document gives neither a definition, so on this firmware they should do nothing.

## The phone app

Two ways in, and only one passes through the Pi:

- **Bluetooth**: straight to the ESP32 (characteristic `fff2` to send, `fff1` to receive), with the same register messages as the serial wire. No AI involved.
- **Wi-Fi remote** (`apps/rc_mode`): a small web server on the dog, port 8080. We found no login in its code and it accepts requests from any web page (`main.py:166`), so anyone on the same Wi-Fi could drive the dog while that app is open.

The on-dog "demo" apps (ball tracking, face follow, gestures, group dance) are ordinary Python programs under `apps/` that call the same library.

## Three things the source predicts, to check on the dog

| ask the dog for | what the servos should actually be told | why |
|---|---|---|
| "turn left 90°" | 63.5° (right: 66.4°) | the code assumes 30° per second; the byte it sends means 21 to 22 |
| servo 12 (thigh) to 60° | 80.5° | the Python library and the firmware scale the same byte with different ranges |
| any thigh angle | up to 27° off, worst at the top of the range | same |

The turn numbers are the commanded rate times the time. They leave out start-up, slip and the gait's own error. The servo row matters for us: **do not use `xgolib`'s `motor()` for sim-to-real work.** Our client (`experiments/link/`) writes angles in degrees through the newer register, which has no such scaling.

## Where our own code can plug in

1. **High level**: give a language model our own list of functions and call our client. Nothing on the dog has to change.
2. **Joint level**: send 15 joint angles at 50 Hz over the serial wire, from the Pi. This is how projects 11 and 12 would run a trained policy.
3. **Firmware**: on the ESP32. Only needed if the wire turns out too slow, or for wheels and legs together, which is project 13's question.
