# Motion AI model

Place `MotionAI-LayeredMix-open.mlpackage` here. SwiftPM copies this folder into the package's resource bundle,
and Motion AI compiles the model on first use (`MotionAIModel`).

TODO(model): the clean open-data model is still being trained. Until it lands, `MotionAIModel.isBundled` is false
and the tests that need the model are skipped. For local experiments, point `MFG_AI_MODEL` at a model that follows
the `layered-mix-v1` contract (see the README, "Model").
