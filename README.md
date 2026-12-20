# ICD-10-CM Code Classifier

Suggest **ICD-10-CM** codes from a free-text diagnosis description: predict the chapter, then rank the most likely 3-character categories and codes.

![Python](https://img.shields.io/badge/Python-071D59?style=flat-square&logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-079E4A?style=flat-square&logo=scikitlearn&logoColor=white)
![NLP](https://img.shields.io/badge/NLP-TF--IDF-071D59?style=flat-square)

## Results

| Task | Metric | Score |
|---|---|---|
| Chapter (22 classes) | Accuracy | **98.9%** |
| Chapter (22 classes) | Macro F1 | **95.3%** |
| Category (1,914 classes) | Top-1 suggestion correct | **92.9%** |
| Category (1,914 classes) | Correct category in top 5 | **96.7%** |

Held-out test set: 20% of 73,639 codes, stratified by chapter. Category scores count the 14,672 test descriptions whose category also appears in training.

<p align="center"><img src="images/confusion_matrix.png" width="75%" alt="Chapter confusion matrix" /></p>

## Example

```text
'type 2 diabetes with kidney complications' → chapter 04 Endocrine & metabolic
  E118   Type 2 diabetes mellitus with unspecified complications   0.531
  E108   Type 1 diabetes mellitus with unspecified complications   0.531
  E119   Type 2 diabetes mellitus without complications            0.492

'acute bronchitis caused by bacteria' → chapter 10 Respiratory
  J209   Acute bronchitis, unspecified                             0.650
  J202   Acute bronchitis due to streptococcus                     0.510
```

## Why not predict the exact code?

The ICD-10-CM code set lists **each code once**. Any code held out for testing never appears in training, so a classifier over exact codes can't predict it, and its accuracy is meaningless. The project reframes the problem the way a coder works:

1. **Chapter classifier:** TF-IDF on word 1–2 grams plus character 3–5 grams (to handle medical word forms like *nephropathy* / *nephritis*), then a linear SVM.
2. **Category suggestions:** cosine nearest neighbours over TF-IDF vectors. They return the closest known descriptions, and their codes become ranked suggestions.

## Run it

```bash
pip install -r requirements.txt
jupyter notebook icd10_classifier.ipynb
```

The [ICD-10-CM 2023 code set](https://www.kaggle.com/datasets/mrhell/icd10cm-codeset-2023) downloads automatically on first run. The notebook saves the trained models to `models/`.

## Limits

Trained on official code descriptions, which are short and formal; real clinical notes are messier and would need extra training data. The tool suggests codes to help a human coder. It does not replace ICD-10-CM coding guidelines or clinical review.

---

Made by **[Mostafa Emad](https://github.com/mostafa93205)** · Health Informatics Management @ MUST · [drhout.blog](https://drhout.blog/)
