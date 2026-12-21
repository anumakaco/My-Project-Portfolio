# Learning to See: Exploring Human and Machine Visual Recognition

**Author:** Chidinma Anumaka  
**Project type:** Independent applied AI and computer vision project  
**Status:** Initial exploratory experiment completed; further research planned

## Motivation

As a mother, I find it fascinating to watch my son learn to recognise animals. He can recognise dogs of different shapes, sizes and colours, yet occasionally calls a cat a dog. This inspired me to ask how machines recognise visual categories, how they generalise from previous experience, and why they sometimes make mistakes.

Learning to See explores these questions through a small practical image-classification experiment using a vision-language foundation model. My 2 year old child's informal responses provide a personal observation that motivates further investigation; they are not a controlled scientific assessment of his development or intelligence.

## Research questions

- How accurately can a pretrained vision-language model distinguish visually diverse cats and dogs without task-specific training?
- What happens when an image is unfamiliar, ambiguous or resembles another category?
- How might the number, diversity and quality of learning examples affect recognition and generalisation?
- How can human feedback and uncertainty management help improve an AI recognition system?

## Methodology

1. Assembled a balanced evaluation set of 16 animal photographs: eight cats and eight dogs.
2. Loaded the pretrained CLIP model (`openai/clip-vit-base-patch32`) through Hugging Face Transformers using PyTorch on a CPU.
3. Used two text prompts: “A photograph of a cat” and “A photograph of a dog”.
4. Generated zero-shot predictions and relative prompt-match scores without fine-tuning the model on the evaluation images.
5. Evaluated predictions against the known image labels using accuracy, precision, recall, F1-score and a confusion matrix. Visualised the scores and an illustrative 80% review threshold.
6. Separately presented the animal images as an informal picture-recognition activity with my son, recorded his spontaneous verbal responses, and allowed images to be skipped. His labels were not used as ground truth or to train the model.

**Technology:** Python, Jupyter Notebook, PyTorch, Hugging Face Transformers, CLIP, Pillow, Pandas, scikit-learn and Matplotlib.

## Results: CLIP animal classification

| Metric | Result |
|---|---:|
| Evaluation images | 16 |
| Cats / dogs | 8 / 8 |
| Correct predictions | 16 |
| Incorrect predictions | 0 |
| Observed accuracy | 100% (16/16) |
| Macro precision | 1.00 |
| Macro recall | 1.00 |
| Macro F1-score | 1.00 |
| Relative CLIP score range | 98.55%–99.97% |

### Confusion matrix

| Actual category | Predicted cat | Predicted dog |
|---|---:|---:|
| Cat | 8 | 0 |
| Dog | 0 | 8 |

Every image was correctly recognised in this small evaluation set. No score fell below the illustrative 80% review threshold. Because there were no incorrect predictions, the experiment could not establish the threshold's ability to identify errors. CLIP scores are relative to the text prompts used; they should not be interpreted as calibrated probabilities of correctness.

## Informal human recognition observations

I showed my son the same set of animal pictures as an everyday, voluntary learning activity. His anonymised response summary is included below.

| Actual animal | Said cat | Said dog | Named another animal | Skipped |
|---|---:|---:|---:|---:|
| Cat (8 images) | 6 | 0 | 0 | 2 |
| Dog (8 images) | 2 | 3 | 2 | 1 |
| **Total** | **8** | **3** | **2** | **3** |

Nine of 13 attempted responses matched the known species labels; four did not. Three images were skipped. The two other animal responses to dog photographs were “cow” and “kangaroo”. These examples prompted questions about which visual features might influence category recognition, but they do not establish why any response was given.

The model was restricted to two candidate labels; my son's responses were open-ended, including the freedom to skip. CLIP also had extensive prior training, whereas human learning develops through embodied experience, language and social interaction. Therefore, these results cannot be treated as a fair comparison or used to draw conclusions about children's abilities. No identifying details, photographs, recordings or individual image-level responses of the child are included in this public note.

## What I learnt

- Zero-shot classification can reuse a foundation model without training a new task-specific classifier.
- Good results on a small, straightforward sample do not demonstrate general reliability.
- A closed-set classifier may confidently choose an incorrect category when the correct category is absent.
- Human recognition and machine classification both involve categorisation and generalisation, but their learning mechanisms and prior experiences differ substantially.
- Human verification should use independently established labels and allow uncertainty, rather than assuming either a human or a model is always correct.

## Limitations

The sample is small and manually selected. The image selection procedure, prior model exposure to these images, and representativeness of the wider population are not established. Results are descriptive, not evidence of generalisation to new breeds or unfamiliar species. No model fine-tuning, comparative ResNet18 experiment, retraining, calibrated threshold or production application has been completed for this project yet. The informal family observation was not a formal human-participants research study.

## Future research and development

| Research direction | Proposed experiment | Evaluation |
|---|---|---|
| Quantity of examples | Fine-tune a ResNet18 classifier with 10, 50 and 100 labelled images per category, using consistent preprocessing and independent test images. | Learning curves, accuracy, macro F1 and variability across repeated runs. |
| Diversity and generalisation | Compare narrow-breed and diverse-breed training sets of matched size; reserve breeds or image groups for independent testing. | Per-breed recall, held-out accuracy and error analysis. |
| Prior knowledge and transfer learning | Evaluate pretrained ResNet18, task-specific fine-tuning and CLIP zero-shot classification on the same independent test set. | Macro F1, calibration, inference time and training cost. Document differences in pretraining. |
| Unfamiliar categories | Introduce foxes, wolves and other non-cat/non-dog images; compare expanded prompts and abstention approaches. | Out-of-distribution rejection, false acceptance and missed-error rates. |
| Visual features and context | Test matched images with changes to background, cropping, pose and lighting; explore Grad-CAM for the CNN and suitable attribution methods for CLIP. | Performance variation and qualitative feature analysis. |
| Learning from corrections | Collect adult-verified errors, retrain a suitable model on corrected training examples and evaluate on separate unseen examples. | Change in error rate, performance by class and risk of regression. |
| Human recognition research | Investigate cognitive-science literature on categorisation, prior knowledge and generalisation. If further systematic human-participant research is proposed, establish an appropriate ethics review, informed consent/assent, age-appropriate design and privacy safeguards before collecting data. | Predefined questions, an appropriate study protocol and cautious interpretation. |
| Human-in-the-loop application | Build a Streamlit prototype that displays model predictions, supports abstention and captures adult-verified corrections. | Review workload, error capture, usability and auditability. |

For future experiments I intend to explore the [Oxford-IIIT Pet Dataset](https://www.robots.ox.ac.uk/~vgg/data/pets/), document image sources and licences, use reproducible train/validation/test splits, and evaluate performance on a fixed independent test set. Any public artefacts will exclude identifiable personal information.

## Relevance to commercial computer vision

This project complements my CardVision trading-card inspection prototype. Both investigate visual recognition, varying appearances, uncertainty and human oversight. The principles extend beyond animal classification: reliable commercial inspection also requires representative data, robust generalisation, clear evaluation, appropriate human review and continuous improvement.

## Further reading

- [CLIP model card: OpenAI CLIP ViT-B/32](https://huggingface.co/openai/clip-vit-base-patch32)
- [Oxford-IIIT Pet Dataset](https://www.robots.ox.ac.uk/~vgg/data/pets/)
- [Lake et al., Building machines that learn and think like people (2017)](https://doi.org/10.1017/S0140525X16001837)

**Project evidence:** The Jupyter notebook, data-source records, classification results and figures are separate artefacts to be added or maintained in this project folder after checking image permissions and removing private responses.
