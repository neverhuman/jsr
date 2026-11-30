//! Built-in 4-tier starter prompt bank for rapid-read personal training.
#![forbid(unsafe_code)]

use super::{PromptItem, PromptTier};

/// Built-in Apache-2.0 starter prompt bank designed for crisp, single-breath rapid reading
/// (5–14 words each, covering English consonant clusters, vowels, fast contractions, minimal
/// pairs, spoken numbers/versions, and modern engineering/CLI speech).
pub fn builtin_starter_prompts() -> Vec<PromptItem> {
    let tier1: &[(&str, &str)] = &[
        (
            "Bright clouds drifted past the quiet harbor before sunrise.",
            "Bright clouds drifted past the quiet harbor before sunrise.",
        ),
        (
            "Fresh coffee steamed beside the wooden keyboard all morning.",
            "Fresh coffee steamed beside the wooden keyboard all morning.",
        ),
        (
            "Sharp glass glinted along the wet gravel trail.",
            "Sharp glass glinted along the wet gravel trail.",
        ),
        (
            "Three brisk runners crossed the narrow wooden bridge together.",
            "Three brisk runners crossed the narrow wooden bridge together.",
        ),
        (
            "Heavy rain drummed steadily on the copper skylight.",
            "Heavy rain drummed steadily on the copper skylight.",
        ),
        (
            "Cold winds swept through the tall spruce valley.",
            "Cold winds swept through the tall spruce valley.",
        ),
        (
            "Quick sparks flashed when the thick cable snapped.",
            "Quick sparks flashed when the thick cable snapped.",
        ),
        (
            "Smooth pebbles rattled under the shallow clear stream.",
            "Smooth pebbles rattled under the shallow clear stream.",
        ),
        (
            "Yellow lamps glowed softly across the empty courtyard.",
            "Yellow lamps glowed softly across the empty courtyard.",
        ),
        (
            "Silver trains glided north past the brick station.",
            "Silver trains glided north past the brick station.",
        ),
        (
            "Warm cedar smoke curled above the stone chimney.",
            "Warm cedar smoke curled above the stone chimney.",
        ),
        (
            "Small finches perched near the mossy garden fence.",
            "Small finches perched near the mossy garden fence.",
        ),
        (
            "Clean linen dried quickly in the crisp breeze.",
            "Clean linen dried quickly in the crisp breeze.",
        ),
        (
            "Dark thunder rumbled beyond the jagged granite ridge.",
            "Dark thunder rumbled beyond the jagged granite ridge.",
        ),
        (
            "Golden leaves tumbled down the steep paved lane.",
            "Golden leaves tumbled down the steep paved lane.",
        ),
        (
            "Soft moss covered every damp boulder near camp.",
            "Soft moss covered every damp boulder near camp.",
        ),
        (
            "Green apples tasted tart after the first frost.",
            "Green apples tasted tart after the first frost.",
        ),
        (
            "Clear bells rang twice from the tall tower.",
            "Clear bells rang twice from the tall tower.",
        ),
        (
            "Thick fog veiled the distant ferry landing.",
            "Thick fog veiled the distant ferry landing.",
        ),
        (
            "Brave pilots guided the craft through rough gusts.",
            "Brave pilots guided the craft through rough gusts.",
        ),
        (
            "Sweet basil grew beside ripe tomatoes in pots.",
            "Sweet basil grew beside ripe tomatoes in pots.",
        ),
        (
            "Blue ink stained the corner of his notebook.",
            "Blue ink stained the corner of his notebook.",
        ),
        (
            "Swift hawks circled high over the dry mesa.",
            "Swift hawks circled high over the dry mesa.",
        ),
        (
            "Loose bolts rattled inside the rusty steel toolbox.",
            "Loose bolts rattled inside the rusty steel toolbox.",
        ),
        (
            "Fine snow dusted the parked bikes along main street.",
            "Fine snow dusted the parked bikes along main street.",
        ),
        (
            "Deep drums echoed across the crowded outdoor plaza.",
            "Deep drums echoed across the crowded outdoor plaza.",
        ),
        (
            "Plump figs ripened slowly under the warm trellis.",
            "Plump figs ripened slowly under the warm trellis.",
        ),
        (
            "Plain oak shelves held stacks of folded maps.",
            "Plain oak shelves held stacks of folded maps.",
        ),
        (
            "Narrow alleys twisted behind the old brass foundry.",
            "Narrow alleys twisted behind the old brass foundry.",
        ),
        (
            "Wild thyme scented the rocky hillside path.",
            "Wild thyme scented the rocky hillside path.",
        ),
        (
            "Strong tides lifted the painted skiff off sand.",
            "Strong tides lifted the painted skiff off sand.",
        ),
        (
            "Gentle waves lapped against the weathered cedar pier.",
            "Gentle waves lapped against the weathered cedar pier.",
        ),
        (
            "Crisp toast smelled great with butter and honey.",
            "Crisp toast smelled great with butter and honey.",
        ),
        (
            "Short shadows stretched east across the soccer pitch.",
            "Short shadows stretched east across the soccer pitch.",
        ),
        (
            "Zebras grazed calmly near the shallow watering hole.",
            "Zebras grazed calmly near the shallow watering hole.",
        ),
        (
            "Jolly jazz players warmed up before the evening show.",
            "Jolly jazz players warmed up before the evening show.",
        ),
        (
            "Very few guests noticed the hidden side door.",
            "Very few guests noticed the hidden side door.",
        ),
        (
            "Both chefs chopped ginger, garlic, and green onions.",
            "Both chefs chopped ginger, garlic, and green onions.",
        ),
        (
            "Thick velvet curtains muted noise from the avenue.",
            "Thick velvet curtains muted noise from the avenue.",
        ),
        (
            "Young foxes darted quickly into the birch thicket.",
            "Young foxes darted quickly into the birch thicket.",
        ),
        (
            "Please pack five dozen sturdy cardboard moving boxes.",
            "Please pack five dozen sturdy cardboard moving boxes.",
        ),
        (
            "Watch how smooth phrasing helps rapid voice capture.",
            "Watch how smooth phrasing helps rapid voice capture.",
        ),
        (
            "Just breathe in once and read at steady pace.",
            "Just breathe in once and read at steady pace.",
        ),
        (
            "Every clear consonant counts when speaking very fast.",
            "Every clear consonant counts when speaking very fast.",
        ),
        (
            "Switch microphones only after locking a fresh profile.",
            "Switch microphones only after locking a fresh profile.",
        ),
        (
            "Measure latency carefully before pushing the release branch.",
            "Measure latency carefully before pushing the release branch.",
        ),
        (
            "Check the quiet noise floor before starting calibration.",
            "Check the quiet noise floor before starting calibration.",
        ),
        (
            "Simple short lines let you train without fatigue.",
            "Simple short lines let you train without fatigue.",
        ),
    ];

    let tier2: &[(&str, &str)] = &[
        // Fast-speech contractions & function-word clusters
        ("I'd've thought they're already done with the build.", "I would have thought they are already done with the build."),
        ("We shouldn't've skipped that last safety check.", "We should not have skipped that last safety check."),
        ("Don't forget to check if it's in the queue or on the stack.", "Do not forget to check if it is in the queue or on the stack."),
        ("She won't be able to join unless we're ready by noon.", "She will not be able to join unless we are ready by noon."),
        ("I'm going to push the branch right after lunch.", "I am going to push the branch right after lunch."),
        ("You'll notice it's much faster when you don't pause.", "You will notice it is much faster when you do not pause."),
        ("They've got a new mic in the studio and it's crisp.", "They have got a new mic in the studio and it is crisp."),
        ("Can you tell whether he's here or there right now?", "Can you tell whether he is here or there right now?"),
        // Minimal pairs & acoustic stress
        ("Pat the bat and pack the back bag quickly.", "Pat the bat and pack the back bag quickly."),
        ("Sip the zip slowly while thin fins spin fast.", "Sip the zip slowly while thin fins spin fast."),
        ("Did he say fifteen frames or fifty frames per second?", "Did he say fifteen frames or fifty frames per second?"),
        ("We can ship today, we cannot ship with broken tests.", "We can ship today, we can not ship with broken tests."),
        ("Coat the goat's gate before the cold gold rain.", "Coat the goat's gate before the cold gold rain."),
        ("Feel the fill and pull the pool cover tight.", "Feel the fill and pull the pool cover tight."),
        ("Run to the rung and ring the right bell.", "Run to the rung and ring the right bell."),
        ("Ship the chip cheap while sheep sleep nearby.", "Ship the chip cheap while sheep sleep nearby."),
        // Spoken numbers, versions & technical CLI phrases
        ("Deploy version 5.0.0 to staging before Friday.", "Deploy version five point zero point zero to staging before Friday."),
        ("Set the sample rate to 16000 hertz mono.", "Set the sample rate to sixteen thousand hertz mono."),
        ("The server returned HTTP 503 for 12 seconds.", "The server returned H T T P five zero three for twelve seconds."),
        ("Run cargo test on the ultra personal crate now.", "Run cargo test on the ultra personal crate now."),
        ("Check git status before merging the feature branch.", "Check git status before merging the feature branch."),
        ("Export the checkpoint to safetensors and quantize to int8.", "Export the checkpoint to safetensors and quantize to int eight."),
        ("Our target is under 40 milliseconds p95 latency.", "Our target is under forty milliseconds p ninety five latency."),
        ("Press backspace to undo a stumble within four seconds.", "Press backspace to undo a stumble within four seconds."),
        ("Switch to turbo mode when reading past 265 words per minute.", "Switch to turbo mode when reading past two hundred sixty five words per minute."),
        ("Compare normal rate against very fast rate on held out dev.", "Compare normal rate against very fast rate on held out dev."),
        ("Keep microphone profiles strictly isolated per audio device.", "Keep microphone profiles strictly isolated per audio device."),
        ("Verify the SHA-256 manifest before activating the bundle.", "Verify the sha two fifty six manifest before activating the bundle."),
        ("Reserve GPU memory cleanly and never block live capture.", "Reserve G P U memory cleanly and never block live capture."),
        ("Log every handoff clearly in the shared agent chat file.", "Log every handoff clearly in the shared agent chat file."),
        ("The total invoice came to $4,250 on March 14.", "The total invoice came to four thousand two hundred fifty dollars on March fourteenth."),
        ("Update the beam width from 12 to 16 for final commit.", "Update the beam width from twelve to sixteen for final commit."),
    ];

    let mut out = Vec::with_capacity(tier1.len() + tier2.len());
    for (disp, spoken) in tier1 {
        out.push(PromptItem::new(
            PromptTier::CorePhonetic,
            "builtin_tier1",
            *disp,
            *spoken,
            None,
        ));
    }
    for (disp, spoken) in tier2 {
        out.push(PromptItem::new(
            PromptTier::FastStress,
            "builtin_tier2",
            *disp,
            *spoken,
            None,
        ));
    }
    out
}
