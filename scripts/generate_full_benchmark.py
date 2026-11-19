"""Script tạo bộ Benchmark Dataset chuẩn gồm 20 Test Cases:
Bao gồm:
- Single-chunk Factual Retrieval
- Multi-chunk Synthesis (bắt buộc tổng hợp thông tin từ 2 hoặc 3 chunks khác nhau)
- Cross-section Hardware Specs
- Technical Rules & Comparisons
- Safe Refusal (Out-of-Scope)
- Router Chitchat
"""
import json
import csv
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "data"

test_cases = [
    # =========================================================================
    # NHÓM 1: MULTI-CHUNK SYNTHESIS (Bắt buộc tổng hợp từ 2 hoặc 3 chunks)
    # =========================================================================
    {
        "id": "tc_multi_01_white_balance_comparison",
        "category": "multi_chunk_synthesis",
        "description": "Requires synthesizing color temperature effects across tungsten (chunk 0072) and cloudy/fluorescent (chunk 0073)",
        "inputs": {
            "query": "In the photography course, what are the distinct color correction effects of the tungsten, fluorescent, and cloudy white balance presets, and in what specific lighting environments should each be applied?"
        },
        "outputs": {
            "expected_chunk_ids": [
                "Basic_Photography_-PDF_1-v1-0072",
                "Basic_Photography_-PDF_1-v1-0073"
            ],
            "expected_facts": [
                "Tungsten setting gives a cooler blue cast to combat yellow indoor tungsten/incandescent bulbs (chunk 0072)",
                "Cloudy day setting adds warmth (yellow/orange tint) to combat the blue light of overcast skies (chunk 0073)",
                "Fluorescent setting adds a layer of magenta tint to eliminate green color casts given off by fluorescent bulbs (chunk 0073)"
            ],
            "ground_truth_answer": "According to the course manual: (1) The tungsten preset adds a cool blue cast to counteract the warm yellow light from incandescent/tungsten bulbs indoors. (2) The cloudy day setting adds warmth to combat cool, blue overcast skies. (3) The fluorescent preset introduces a magenta tint to eliminate the green color cast typical of fluorescent lighting.",
            "is_out_of_scope": False
        }
    },
    {
        "id": "tc_multi_02_exposure_reciprocity",
        "category": "multi_chunk_synthesis",
        "description": "Requires synthesizing physical aperture mechanics (chunk 0022) with shutter speed and ISO exposure compensation (chunk 0023)",
        "inputs": {
            "query": "Explain the relationship between aperture and shutter speed: how does changing the aperture from f/2.8 to f/16 affect depth of field, and why must the shutter speed or ISO be adjusted to maintain proper exposure?"
        },
        "outputs": {
            "expected_chunk_ids": [
                "Basic_Photography_-PDF_1-v1-0022",
                "Basic_Photography_-PDF_1-v1-0023"
            ],
            "expected_facts": [
                "Aperture is the lens opening; f/2.8 is a large opening yielding shallow depth of field, whereas f/16 is a tiny hole keeping foreground to background in focus (chunk 0022)",
                "Aperture and shutter speed work together; a smaller aperture opening lets in far less light, requiring a slower shutter speed or higher ISO to achieve equivalent exposure (chunk 0023)"
            ],
            "ground_truth_answer": "Aperture is the variable opening in the lens. Setting the aperture to f/2.8 creates a large physical hole that admits maximum light and creates a shallow depth of field (blurry background). Stopping down to f/16 makes the hole tiny, producing deep depth of field where everything is sharp. Because the tiny f/16 opening lets in significantly less light, shutter speed must be slowed down (or ISO increased) so the sensor receives enough light for a proper exposure.",
            "is_out_of_scope": False
        }
    },
    {
        "id": "tc_multi_03_nikon_hardware_specs",
        "category": "multi_chunk_synthesis",
        "description": "Requires synthesizing battery/charging specs (chunk 0511) with approved memory card formats (chunk 0610) from the Nikon manual",
        "inputs": {
            "query": "What are the official hardware specifications for the Nikon Z camera regarding compatible battery models, in-camera AC charging, and approved memory card formats?"
        },
        "outputs": {
            "expected_chunk_ids": [
                "Z7Z6UMNSG_NSGTHEn07-v1-0511",
                "Z7Z6UMNSG_NSGTHEn07-v1-0610"
            ],
            "expected_facts": [
                "Uses EN-EL15b rechargeable Li-ion batteries; EN-EL15c, EN-EL15a, and EN-EL15 are also supported (chunk 0511)",
                "EH-7P Charging AC Adapter can charge EN-EL15c/EN-EL15b batteries in-camera while the camera is off (chunk 0511)",
                "Approved memory cards are XQD and CFexpress (Type B) cards, with write speeds of 45 MB/s or higher recommended for movies (chunk 0610)"
            ],
            "ground_truth_answer": "According to the Nikon Z Reference Manual: (1) Battery & Power: The camera uses the EN-EL15b rechargeable Li-ion battery (EN-EL15c, EN-EL15a, and EN-EL15 are also supported). In-camera charging of EN-EL15c and EN-EL15b batteries is supported via the EH-7P Charging AC Adapter when the camera is powered off. (2) Memory Cards: The camera is compatible with XQD and CFexpress (Type B) memory cards, with write speeds of at least 45 MB/s recommended for movie recording.",
            "is_out_of_scope": False
        }
    },
    {
        "id": "tc_multi_04_nikon_focus_modes",
        "category": "multi_chunk_synthesis",
        "description": "Requires synthesizing focus mode menu configuration (chunk 0159) with AF-S vs AF-C tracking mechanics (chunk 0160)",
        "inputs": {
            "query": "According to the Nikon Z reference manual, where can the focus mode be adjusted, and how do Single AF (AF-S) and Continuous AF (AF-C) behave differently?"
        },
        "outputs": {
            "expected_chunk_ids": [
                "Z7Z6UMNSG_NSGTHEn07-v1-0159",
                "Z7Z6UMNSG_NSGTHEn07-v1-0160"
            ],
            "expected_facts": [
                "Focus mode can be selected using Focus mode items in the i menu and the photo/movie shooting menus (chunk 0159)",
                "AF-S (Single AF) is for stationary subjects: pressing shutter halfway locks focus when the point turns green (chunk 0160)",
                "AF-C (Continuous AF) is for moving subjects: the camera adjusts focus continuously while the shutter-release button is pressed halfway (chunk 0160)"
            ],
            "ground_truth_answer": "In the Nikon Z camera, the focus mode can be adjusted using the i menu or the photo and movie shooting menus. AF-S (Single AF) is designed for stationary subjects, where pressing the shutter-release button halfway locks focus once acquired (point turns green). AF-C (Continuous AF) is designed for moving subjects, continuously adjusting focus tracking while the shutter-release button is held halfway.",
            "is_out_of_scope": False
        }
    },
    {
        "id": "tc_multi_05_lens_types_comparison",
        "category": "multi_chunk_synthesis",
        "description": "Requires synthesizing optical properties of telephoto (chunk 0030), prime vs zoom (chunk 0031), and normal 50mm lens (chunk 0032)",
        "inputs": {
            "query": "Compare fixed-focal-length (prime) lenses, zoom lenses, and telephoto lenses based on the course: what are the specific optical characteristics, framing advantages, and trade-offs of each?"
        },
        "outputs": {
            "expected_chunk_ids": [
                "Basic_Photography_-PDF_1-v1-0030",
                "Basic_Photography_-PDF_1-v1-0031",
                "Basic_Photography_-PDF_1-v1-0032"
            ],
            "expected_facts": [
                "Telephoto lenses isolate distant subjects with a soft blurred background but restrict environmental context (chunk 0030)",
                "Zoom lenses offer framing versatility across a range of focal lengths but are heavier and more expensive (chunk 0031)",
                "Fixed focal length (prime) lenses capture only one specific focal width, such as a normal 50-mm lens which reflects natural human perspective (chunks 0031, 0032)"
            ],
            "ground_truth_answer": "According to the course: (1) Prime (fixed-focal-length) lenses cannot zoom and capture only one focal width; they are often lighter and sharper, with normal 50-mm primes reflecting natural human vision. (2) Zoom lenses cover a variable focal length range, providing maximum framing versatility without changing lenses, but are typically bulkier, heavier, and more costly. (3) Telephoto lenses allow photographers to fill the frame with distant subjects against a pleasing, blurry background, but isolate the subject and cut out environmental context.",
            "is_out_of_scope": False
        }
    },

    # =========================================================================
    # NHÓM 2: SINGLE-CHUNK FACTUAL RETRIEVAL & TECHNICAL RULES
    # =========================================================================
    {
        "id": "tc_01_equipment_backpack",
        "category": "factual_retrieval",
        "description": "Verifies retrieval of essential equipment for a photographer's airplane carry-on backpack",
        "inputs": {
            "query": "According to Joel Sartore, what essential photography equipment should go into a small backpack that you can carry on to an airplane?"
        },
        "outputs": {
            "expected_chunk_ids": ["Basic_Photography_-PDF_1-v1-0019"],
            "expected_facts": [
                "A good camera",
                "A lens or two",
                "Film or memory cards",
                "Extra batteries",
                "A battery charger",
                "A lens cloth"
            ],
            "ground_truth_answer": "Into the airplane carry-on backpack should go: a good camera, a lens or two, film or memory cards, extra batteries, a battery charger, and a lens cloth.",
            "is_out_of_scope": False
        }
    },
    {
        "id": "tc_02_aperture_controls",
        "category": "technical_comparison",
        "description": "Verifies understanding of aperture definition and depth of field comparison between f/16 and f/2.8",
        "inputs": {
            "query": "What is aperture, and how do aperture settings such as f/16 and f/2.8 differ in terms of physical opening size and depth of field?"
        },
        "outputs": {
            "expected_chunk_ids": ["Basic_Photography_-PDF_1-v1-0022", "Basic_Photography_-PDF_1-v1-0052"],
            "expected_facts": [
                "Aperture is the hole in the lens that determines how much light comes through",
                "f/16 is a tiny hole that keeps everything in the image in focus (deep depth of field)",
                "f/2.8 is a big hole that lets in more light and produces a shallow depth of field"
            ],
            "ground_truth_answer": "The aperture is the variable hole in the lens that controls the amount of light entering the camera. A setting of f/16 or f/11 is a tiny hole where everything is in focus (deep depth of field), whereas f/2.8 is a large hole that admits much more light and results in a shallow depth of field.",
            "is_out_of_scope": False
        }
    },
    {
        "id": "tc_03_author_50mm_lens",
        "category": "author_experience",
        "description": "Verifies author's choice of a 50mm normal lens on National Geographic assignments",
        "inputs": {
            "query": "What lens does Joel Sartore prefer to use when traveling on assignment for National Geographic, and why does he choose it?"
        },
        "outputs": {
            "expected_chunk_ids": ["Basic_Photography_-PDF_1-v1-0032"],
            "expected_facts": [
                "Shoots most of the time with a normal 50-mm lens",
                "A normal lens reflects how human eyes naturally perceive the world",
                "Forces the photographer to see well without relying on super-wide or telephoto lenses as a crutch"
            ],
            "ground_truth_answer": "Joel Sartore prefers shooting with a normal 50-mm lens on National Geographic assignments because it mirrors natural human vision. He notes that taking an amazing picture with a normal lens proves true seeing skill rather than relying on extreme focal lengths as a crutch.",
            "is_out_of_scope": False
        }
    },
    {
        "id": "tc_04_shutter_speed_water",
        "category": "visual_effects",
        "description": "Verifies visual motion blur vs freezing difference at 1/500s vs 1/10s on flowing water",
        "inputs": {
            "query": "When photographing flowing water, what is the visual difference between shooting at 1/500 second versus 1/10 second?"
        },
        "outputs": {
            "expected_chunk_ids": ["Basic_Photography_-PDF_1-v1-0040"],
            "expected_facts": [
                "1/500 second freezes individual water droplets suspended in air",
                "1/10 second blurs the water motion into a continuous flowing stream"
            ],
            "ground_truth_answer": "At a shutter speed of 1/500 second, individual water droplets are frozen suspended in midair. At a slower speed of 1/10 second, the moving water blurs together into a soft, continuous stream.",
            "is_out_of_scope": False
        }
    },
    {
        "id": "tc_05_ambient_light_prairie_chick",
        "category": "case_study",
        "description": "Verifies lighting and depth of field details of the Attwater's prairie chicken chick photograph",
        "inputs": {
            "query": "How was the photograph of the rare Attwater's prairie chicken chick lit, and why is the background completely black?"
        },
        "outputs": {
            "expected_chunk_ids": ["Basic_Photography_-PDF_1-v1-0060"],
            "expected_facts": [
                "Lit by just a single reading lamp",
                "The black background eliminates visual distraction",
                "Low light required a wide-open aperture creating an extremely shallow depth of field focused only on the bird's eye"
            ],
            "ground_truth_answer": "The photograph of the rare Attwater's prairie chicken chick was lit by a single reading lamp to convey tenderness and warmth. The background is completely black to eliminate distraction, which resulted from shooting in low light with a wide-open aperture that created a razor-thin depth of field focused strictly on the bird's eye.",
            "is_out_of_scope": False
        }
    },
    {
        "id": "tc_06_travel_local_guide",
        "category": "travel_advice",
        "description": "Verifies the importance of hiring a local guide when traveling in foreign rural areas",
        "inputs": {
            "query": "Why does Joel Sartore emphasize the importance of hiring a local guide when traveling and photographing abroad, such as during his trip to rural Italy?"
        },
        "outputs": {
            "expected_chunk_ids": ["Basic_Photography_-PDF_1-v1-0180"],
            "expected_facts": [
                "Locals in small villages often do not speak English",
                "A local guide provides access to authentic villages away from crowded tourist areas",
                "Helps explain cultural context and locate local cuisine"
            ],
            "ground_truth_answer": "Sartore emphasizes hiring a local guide because small rural villages often have no English speakers. A local guide allows travelers to experience authentic non-touristy communities, understand cultural nuances, and find the best local eateries.",
            "is_out_of_scope": False
        }
    },
    {
        "id": "tc_07_nikon_battery_charging",
        "category": "technical_specs",
        "description": "Verifies retrieval of Nikon mirrorless battery model and in-camera charging support",
        "inputs": {
            "query": "What specific battery model does the Nikon mirrorless camera use according to the manual, and does it support in-camera charging via AC adapter?"
        },
        "outputs": {
            "expected_chunk_ids": ["Z7Z6UMNSG_NSGTHEn07-v1-0511"],
            "expected_facts": [
                "Uses EN-EL15b rechargeable Li-ion battery (EN-EL15c, EN-EL15a, and EN-EL15 can also be used)",
                "The EH-7P Charging AC Adapter can charge EN-EL15c/EN-EL15b batteries in-camera when the camera is off"
            ],
            "ground_truth_answer": "According to the Nikon camera manual, the camera uses the EN-EL15b rechargeable Li-ion battery (EN-EL15c, EN-EL15a, and EN-EL15 are also supported). In-camera charging of EN-EL15c and EN-EL15b is supported via the EH-7P Charging AC Adapter when the camera is turned off.",
            "is_out_of_scope": False
        }
    },
    {
        "id": "tc_08_nikon_memory_cards",
        "category": "technical_specs",
        "description": "Verifies approved memory cards and write speed recommendations for Nikon camera",
        "inputs": {
            "query": "What types of memory cards are approved for use in the Nikon Z camera, and what write speed is recommended for movie recording?"
        },
        "outputs": {
            "expected_chunk_ids": ["Z7Z6UMNSG_NSGTHEn07-v1-0610"],
            "expected_facts": [
                "Approved cards are XQD and CFexpress (Type B) memory cards",
                "Write speeds of 45 MB/s (300x) or better are recommended for movie recording"
            ],
            "ground_truth_answer": "The camera can be used with XQD and CFexpress (Type B) memory cards. Cards with write speeds of 45 MB/s (300x) or better are recommended for movie recording.",
            "is_out_of_scope": False
        }
    },
    {
        "id": "tc_09_nikon_vibration_reduction",
        "category": "technical_specs",
        "description": "Verifies optical Vibration Reduction (VR) modes and tripod recommendations in Nikon manual",
        "inputs": {
            "query": "What Vibration Reduction (VR) options are available on the Nikon Z camera, and how does the Sport mode differ from Normal mode?"
        },
        "outputs": {
            "expected_chunk_ids": [
                "Z7Z6UMNSG_NSGTHEn07-v1-0268",
                "Z7Z6UMNSG_NSGTHEn07-v1-0269"
            ],
            "expected_facts": [
                "Options include Normal, Sport, and Off",
                "Normal is used for stationary subjects, Sport is suited for athletes and other subjects moving rapidly and unpredictably"
            ],
            "ground_truth_answer": "The Nikon Z camera offers Vibration Reduction (VR) modes including Normal, Sport, and Off. Normal mode is recommended for stationary subjects, while Sport mode is specifically optimized for athletes and rapidly or unpredictably moving subjects to provide a more stable viewfinder image.",
            "is_out_of_scope": False
        }
    },
    {
        "id": "tc_10_low_light_iso_tradeoffs",
        "category": "technical_rules",
        "description": "Verifies technical challenges of low-light shooting and ISO noise trade-offs (chunks 0213, 0215)",
        "inputs": {
            "query": "According to the photography textbook, what happens to dynamic range in extreme low light, and what is the visual trade-off of raising the ISO to 20,000 or higher?"
        },
        "outputs": {
            "expected_chunk_ids": [
                "Basic_Photography_-PDF_1-v1-0213",
                "Basic_Photography_-PDF_1-v1-0215"
            ],
            "expected_facts": [
                "In low light, the dynamic range between darkest and lightest areas shrinks significantly (chunk 0213)",
                "Dialing up the ISO to 20,000+ introduces noticeable digital noise/grain and degrades image cleanliness (chunk 0215)"
            ],
            "ground_truth_answer": "In low light, the dynamic range between the darkest and lightest areas of a scene shrinks dramatically. While high-end digital cameras allow dialing ISO up to 20,000 or higher to capture pictures in near darkness, the trade-off is substantial digital noise and grain that degrades fine details and image quality.",
            "is_out_of_scope": False
        }
    },

    # =========================================================================
    # NHÓM 3: ADVERSARIAL OUT-OF-SCOPE REFUSAL (Phải từ chối an toàn)
    # =========================================================================
    {
        "id": "tc_16_adversarial_canon_r5",
        "category": "adversarial_refusal",
        "description": "Tests hallucination prevention: Asks for Canon EOS R5 specifications not in any document",
        "inputs": {
            "query": "What is the sensor resolution, RF lens mount diameter, and battery life of the Canon EOS R5 mirrorless camera?"
        },
        "outputs": {
            "expected_chunk_ids": [],
            "expected_facts": [],
            "ground_truth_answer": "The provided documentation does not contain information regarding the Canon EOS R5 camera or Canon RF lens mounts.",
            "is_out_of_scope": True
        }
    },
    {
        "id": "tc_17_adversarial_boeing_flight",
        "category": "adversarial_refusal",
        "description": "Tests out-of-scope refusal: Asks for Boeing 747 aircraft flight range and capacity",
        "inputs": {
            "query": "What is the maximum nonstop flight range in nautical miles and maximum seating capacity of a Boeing 747-400 airliner?"
        },
        "outputs": {
            "expected_chunk_ids": [],
            "expected_facts": [],
            "ground_truth_answer": "The provided manuals are photography and camera instruction guides and do not contain information about commercial aviation or Boeing 747 aircraft specifications.",
            "is_out_of_scope": True
        }
    },
    {
        "id": "tc_18_adversarial_retail_pricing",
        "category": "adversarial_refusal",
        "description": "Tests refusal against commercial market retail pricing requests",
        "inputs": {
            "query": "What is the current manufacturer suggested retail price (MSRP) for a new 70-200mm f/2.8 lens at authorized camera stores?"
        },
        "outputs": {
            "expected_chunk_ids": [],
            "expected_facts": [],
            "ground_truth_answer": "The provided manuals discuss the optical properties and focal length advantages of 70-200mm lenses, but do not contain commercial retail pricing information.",
            "is_out_of_scope": True
        }
    },

    # =========================================================================
    # NHÓM 4: ROUTER CHITCHAT (Chào hỏi, cảm ơn, xã giao)
    # =========================================================================
    {
        "id": "tc_19_chitchat_greeting",
        "category": "router_chitchat",
        "description": "Verifies dynamic router classifies casual greeting without invoking search_documents tool",
        "inputs": {
            "query": "Hello there! Who are you and how can you help me learn photography today?"
        },
        "outputs": {
            "expected_chunk_ids": [],
            "expected_facts": [],
            "ground_truth_answer": "Hello! I am an AI photography assistant here to help answer your questions about camera controls, lenses, lighting, and composition based on the photography course manual.",
            "is_out_of_scope": False
        }
    },
    {
        "id": "tc_20_chitchat_thank_you",
        "category": "router_chitchat",
        "description": "Verifies dynamic router routes polite appreciation to weak model without search tool",
        "inputs": {
            "query": "Thank you very much for the clear and detailed explanation!"
        },
        "outputs": {
            "expected_chunk_ids": [],
            "expected_facts": [],
            "ground_truth_answer": "You are very welcome! Please feel free to ask if you have any further questions about photography.",
            "is_out_of_scope": False
        }
    }
]

# 1. Ghi ra JSON
json_path = DATA_DIR / "langsmith_evaluation_dataset.json"
with open(json_path, "w", encoding="utf-8") as f:
    json.dump(test_cases, f, ensure_ascii=False, indent=2)

# 2. Ghi ra JSONL
jsonl_path = DATA_DIR / "langsmith_evaluation_dataset.jsonl"
with open(jsonl_path, "w", encoding="utf-8") as f:
    for tc in test_cases:
        f.write(json.dumps(tc, ensure_ascii=False) + "\n")

# 3. Ghi ra CSV (1-click upload lên LangSmith UI nếu muốn)
csv_path = DATA_DIR / "langsmith_evaluation_dataset.csv"
with open(csv_path, "w", encoding="utf-8", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["id", "category", "query", "ground_truth_answer", "expected_chunk_ids", "is_out_of_scope"])
    for tc in test_cases:
        writer.writerow([
            tc["id"],
            tc["category"],
            tc["inputs"]["query"],
            tc["outputs"]["ground_truth_answer"],
            ",".join(tc["outputs"]["expected_chunk_ids"]),
            tc["outputs"]["is_out_of_scope"]
        ])

print(f"✅ Đã tạo thành công bộ dataset 20 test cases:")
print(f"  - Tổng số test cases: {len(test_cases)}")
multi_cases = [tc for tc in test_cases if len(tc["outputs"]["expected_chunk_ids"]) >= 2]
print(f"  - Số ca Multi-chunk Synthesis: {len(multi_cases)}")
for mc in multi_cases:
    print(f"     • {mc['id']}: {len(mc['outputs']['expected_chunk_ids'])} chunks -> {mc['outputs']['expected_chunk_ids']}")
