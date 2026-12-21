# CardVision — AI-assisted trading card inspection

**Author:** Chidinma Anumaka  
**Project type:** Independent computer vision and applied AI portfolio project

## Business problem

Trading card inspection combines identification, examination of physical condition and expert judgement. CardVision explores how AI can support human graders by identifying candidate cards, measuring visible features and prioritising inspections that require detailed manual review. It is an experimental decision-support system, not an official grading or authentication service.

## Approach

- Prepared a labelled dataset of 152 Pokémon card images across Bulbasaur, Charizard and Pikachu.
- Fine-tuned a pretrained ResNet18 convolutional neural network in PyTorch for image classification on a CPU.
- Evaluated performance with accuracy, precision, recall, F1-score, confusion matrices and confidence analysis; investigated predictions using Grad-CAM.
- Prototyped OpenCV boundary detection, perspective correction, centring measurement, and screening of potential corner, edge and surface defects.
- Explored EasyOCR, regular expressions and reference-table matching for text-based card identification.
- Built a Streamlit interface with adjustable classification confidence thresholds and detailed manual review status.

## Dataset and initial results

| Class | Training | Validation | Test |
|---|---:|---:|---:|
| Bulbasaur | 22 | 5 | 5 |
| Charizard | 42 | 9 | 9 |
| Pikachu | 42 | 9 | 9 |
| **Total** | **106** | **23** | **23** |

| Metric | Initial result |
|---|---:|
| Test accuracy | 86.96% (20/23) |
| Macro F1-score | 0.85 |
| Final training accuracy | 90.57% |
| Final validation accuracy | 86.96% |
| Detailed reviews at 80% threshold | 15/23 (65.22%) |
| Observed errors flagged for detailed review | 3/3 (100%) |

The initial test set was small. These figures are prototype results, not estimates of production grading reliability.

## Demonstration: handling model uncertainty

In the final Streamlit demonstration, a Bulbasaur card was incorrectly classified as Charizard with 46.45% confidence. OCR correctly recognised the name "bulbasaur". Because the confidence was below the selected 80% threshold, CardVision displayed **Detailed Manual Review**. The example demonstrates how multiple sources of evidence and review safeguards can support, rather than replace, human judgement.

## Key engineering challenges

| Challenge | Response |
|---|---|
| CPU-only hardware | Used CPU-based training and inference. |
| Unreliable grayscale boundary detection | Introduced HSV segmentation for the blue card back and applied perspective correction. |
| Unsuccessful automated inner-boundary detection | Added failure handling and used approximate manual corner selection; measured horizontal centring of 47.65:52.35 and vertical centring of 45.38:54.62. |
| Artwork mistaken for scratches | Treated detected features as potential defects requiring expert validation. |
| Small collector-number text | Explored OCR preprocessing, regex and reference matching; referred unrecognised metadata for review. |
| Notebook dependencies and module imports | Reused Python functions and previously saved model weights, and resolved path, import and array-shape issues. |

## Technology stack

Python, Anaconda, Jupyter Notebook, PyTorch, torchvision, ResNet18, OpenCV, NumPy, Pandas, scikit-learn, Matplotlib, Grad-CAM, EasyOCR and Streamlit. Power BI was explored for inspection performance monitoring.

## Future improvements

- Expand the dataset and establish independent, representative test sets.
- Standardise image capture, lighting and geometry.
- Validate OCR, identity matching and physical defect detection against expert-labelled ground truth.
- Calibrate confidence scores and audit routine predictions, including possible high-confidence errors.
- Introduce controlled model versioning, monitoring, reviewer feedback and retraining criteria.
- Evaluate latency, throughput, manual review workload and commercial reliability.

## Scope and status

This case study documents the implemented prototype and its observed results. Automated grading accuracy, authenticity verification, surface defect accuracy and production-scale performance are not established. No official grade is assigned. Source notebooks, model weights, data and any screenshots should only be uploaded after checking their accuracy, provenance, sharing permissions and confidentiality.

## Foundation Model and Visual Similarity Experiments

Extended CardVision with OpenAI's pretrained CLIP vision-language foundation model using Hugging Face Transformers.

### Zero-Shot Classification

Evaluated CLIP on six trading card images across three character categories without task-specific retraining.

- Correct predictions: 6/6
- Classification accuracy: 100%

### Visual Similarity Search

Generated 512-dimensional image embeddings and used cosine similarity to retrieve the closest matching cards.

- Correct top-1 character matches: 5/6
- Retrieval accuracy: 83.33%

One Pikachu image was incorrectly matched to Charizard, demonstrating the limitations of visual similarity when used independently.

These small-scale experiments illustrate the potential of combining foundation models, visual similarity, OCR and expert verification for AI-assisted card identification. Further validation with larger, representative datasets is required before commercial deployment.
