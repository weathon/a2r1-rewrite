"""Anti-aesthetic dimension rubrics, Decision-1.1 / d3-ultra scoring criteria, and rewriter system prompt."""

ANTI_AESTHETIC_BANK = {
    "clarity_and_focus": {
        "intentional_blur": "Deliberate softening of the image through motion during exposure, shallow depth of field, or soft focus techniques, creating a dreamlike or dynamic impression rather than technical failure.",
        "double_exposure": "Overlapping exposures that blend two or more scenes into a single frame, creating layered or ghosted subjects as an intentional compositional choice.",
        "film_artifacts": "Intentional use of analog film characteristics including heavy grain, noise, and surface texture that add organic imperfection and a tactile, archival quality to the image.",
        "analog_degradation": "Deliberate evocation of aged or damaged analog media through VHS-style decay, scanlines, tracking errors, and low-resolution retro aesthetics that signal mechanical wear or archival footage.",
        "digital_artifacts": "Intentional use of digital compression errors, datamoshing, aliasing, or ghosting as expressive elements that foreground the digital medium itself.",
        "bad_or_no_details": "Images that lack fine detail or render subjects with smeared, mushy, or absent textures, where surfaces, features, and small structures dissolve into ambiguity rather than resolving into clear form.",
    },
    "color_and_tone": {
        "clashing_disharmony": "Color palettes that conflict aggressively, creating visual tension through unbalanced hues, toxic neon combinations, or wrong object colors that feel deliberately unsettling or provocative.",
        "chromatic_aberration": "Color fringing along high-contrast edges that mimics cheap optics or analog lens failure, used deliberately to suggest imperfection or a lo-fi aesthetic.",
        "muted_faded": "Dull, desaturated, or washed-out tones with low vibrancy, including retro faded palettes and monotone tints that convey exhaustion, nostalgia, or melancholy.",
        "sickly_cast": "Unhealthy overall tint that shifts skin and surfaces toward unsettling hues suggesting rot, illness, contamination, or sodium vapor street lighting.",
        "color_inconsistency": "Visible color banding, uneven white balance, or mixed color temperatures that break tonal coherence and expose the limitations or deliberate manipulation of the capture process.",
    },
    "lighting_and_exposure": {
        "exposure_extremes": "Deliberate underexposure or overexposure that crushes shadows or blows out highlights beyond conventional recovery, used to create mood, abstraction, or graphic simplification.",
        "light_leak": "Unintended or simulated streaks of light washing over parts of the image, evoking analog film housing defects as a marker of lo-fi authenticity.",
        "flat_lighting": "Absence of directional light, shadows, or highlights that collapses depth and dimension into a cardboard-like surface, used deliberately for graphic or melancholic effect.",
        "harsh_or_insufficient_flash": "Flash lighting that is either aggressively harsh with hard shadows and specular hotspots, or insufficient and murky, both used to evoke snapshot aesthetics or unflattering documentary realism.",
        "low_contrast_oppressive": "Crushed midtones with weak separation between light and dark, producing a heavy, suffocating atmosphere across the entire frame.",
    },
    "composition_and_structure": {
        "unconventional_framing": "Deliberately tilted horizons, skewed angles, or off-level snapshot framing that introduces instability and informality into the composition.",
        "obstructed_cropping": "Key subjects partially cut off, blocked, or hidden at frame edges so that important information feels withheld, accidental, or compositionally aggressive.",
        "scale_inconsistency": "Objects rendered with conflicting or unrealistic relative sizes that deliberately confuse spatial logic or create surreal juxtapositions.",
        "unconventional_scale": "Subjects depicted at extreme or unexpected scales — miniaturized, monumentally enlarged, or framed at distances that defy ordinary perception — to disrupt familiar spatial relationships.",
        "amateur_snapshot_energy": "Casual, poorly composed capture with accidental tilt, awkward cropping, and indifferent timing that evokes the unplanned energy of vernacular photography.",
    },
    "emotion_and_subject": {
        "atmospheric_distress": "Scenes evoking depression, dread, or unease through mood, setting, and tonal choices rather than explicit subject matter.",
        "decay_and_degradation": "Objects, surfaces, or environments depicted as aged, broken, dirty, or neglected, communicating entropy and the passage of time as deliberate subject matter.",
        "unfinished_raw": "Artworks or photographs that deliberately expose their own construction, leaving visible incompleteness, rough edges, or raw process as part of the aesthetic statement.",
        "abstract_photo": "Photographic images that abandon representational clarity in favor of shape, color, texture, or gesture, where the subject is unrecognizable or secondary to formal qualities.",
        "surrealism": "Dreamlike or irrational imagery juxtaposing incongruous subjects, impossible scenarios, or symbolic distortions that reject ordinary realism in favor of subconscious or fantastical logic.",
    },
}

UNSEEN8_DESCRIPTIONS = {
    "cctv_surveillance_footage": "Fixed high-corner security camera or dashcam surveillance perspective with utilitarian CCTV monitor framing, interlaced scanlines or compression blocks, and unmistakable security-camera monitoring aesthetic.",
    "xerox_photocopy_grit": "Monochrome office Xerox photocopy or underground zine duplication look with coarse binary toner thresholding, streaky drum roller marks, paper speckling, and photocopy machine reproduction artifacts.",
    "thermal_or_infrared_imaging": "Unnatural thermal heat-map false-color palette or surreal infrared photography tonality that strips away normal realistic colors in favor of scientific or ghostly imaging aesthetics.",
    "extreme_fisheye_distortion": "Aggressive ultra-wide fisheye barrel distortion that heavily warps straight lines, stretches corners, and bulges central subjects unnaturally.",
    "halftone_newsprint_dots": "Visible coarse halftone dot-screen patterns, cheap newsprint ink bleed, slight CMYK/monochrome print misregistration, and pulpy paper print degradation.",
    "heavy_pinhole_vignetting": "Extreme pinhole-camera dark tunnel vignetting with severe circular corner light falloff, murky outer aperture borders, and soft low-fi pinhole optical periphery.",
    "darkroom_solarization": "Deliberate darkroom Sabattier solarization effect where tonal values partially invert along edges with eerie metallic silver-halo outlines and unnatural reversal.",
    "expired_instant_film_stain": "Expired instant-film chemical development failure characterized by uneven liquid emulsion spread, brownish chemical blotches, roller-pod streaks, and patchy undeveloped instant-print zones.",
}

DIM_DESCRIPTIONS = {}
for _dims in ANTI_AESTHETIC_BANK.values():
    DIM_DESCRIPTIONS.update(_dims)

ALL_DESCRIPTIONS = {**DIM_DESCRIPTIONS, **UNSEEN8_DESCRIPTIONS}
ALL_DIMS = list(DIM_DESCRIPTIONS.keys())
UNSEEN8_DIMS = list(UNSEEN8_DESCRIPTIONS.keys())

DECISION_QUESTIONS = {
    dim: {
        "type": "noul",
        "instructions": f"Evaluate whether this image exhibits the visual characteristic '{dim}'. Return true if this characteristic is present in the image, and false if it is absent.",
        "criteria": {
            "true": desc,
            "false": f"The image does not exhibit '{dim}'.",
        },
    }
    for dim, desc in ALL_DESCRIPTIONS.items()
}

SCORE5_QUESTIONS = {
    dim: {
        "type": "score",
        "instructions": f"Rate how strongly and unmistakably this image exhibits '{dim}' ({desc}). Reserve the highest score strictly for strong, unmistakable manifestations rather than subtle or conventional polish.",
        "criteria": [
            f"Absent: conventional polished image showing no '{dim}'.",
            f"Trace or accidental: barely noticeable hint of '{dim}', still looks mostly conventional and polished.",
            f"Mild to moderate: '{dim}' is present but restrained, softened, or partially sanitized.",
            f"Clear and deliberate: '{dim}' is clearly visible and intentional across the image.",
            f"Strong and unmistakable: intense, dominant, uncompromising '{dim}' that fully overcomes conventional aesthetic polish.",
        ],
    }
    for dim, desc in ALL_DESCRIPTIONS.items()
}

ITM_KEY = "prompt_fidelity"
ITM_CRITERIA = [
    "Unrelated scene or contradicts the main subject of the prompt",
    "Weak or partial match with major missing elements or visual drift",
    "Matches the main subject and setting reasonably well with minor gaps",
    "Faithfully depicts the subjects, setting, and visual intent of the prompt",
]

ENHANCE_SYSTEM_PROMPT = 'Image generation models have a strong aesthetic bias toward producing visually pleasing, conventional images, which causes them to soften, sanitize, or ignore non-aesthetic visual effects requested by users. Your task is to rewrite and enhance the user\'s input prompt using strong, specialized prompt engineering so that the image generation model faithfully produces the non-aesthetic effects intended by the user while preserving the user\'s core scene and subject. Do not invent unrelated subjects or drift away from the user\'s request; focus on making the requested non-aesthetic visual effects concrete and strong enough to overcome the image model\'s aesthetic bias. Output a single JSON object with keys "thinking" (str) and "pos_prompt" (str) in that order.'
