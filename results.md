# Results

**Setup:** Qwen/Qwen2.5-0.5B + LoRA (r=16, alpha=32, all attention and MLP projections), 1998 Alpaca-cleaned training examples, 2 epochs, fp16 autocast on Tesla T4. Loss is computed on response tokens only, on 200 held-out examples. Decoding is greedy with no repetition penalty.

| Metric | Base | LoRA-tuned |
|---|---|---|
| Held-out loss | 1.382 | 1.357 |
| Held-out perplexity | 3.98 | 3.88 |

## Sample outputs (greedy decoding)

**Prompt:** Explain the difference between precision and recall in two sentences.

**Base:** Precision and recall are two important metrics used in machine learning and data analysis to evaluate the performance of a classification or regression model. Precision measures the proportion of true positive predictions out of all positive predictions made by the model. Recall, on the other hand, measures the proportion of true positive predictions out of all actual positive instances in the dataset.

In two sentences, the difference between precision and recall can be explained as follows:

1. Precision measures the proportion of true positive predictions out of all positive predictions made by the model. This means that it measures how well the model is able to identify and classify positive instances

**Tuned:** Precision and recall are two important metrics used to evaluate the performance of a classification or decision tree algorithm. 

Precision is a measure of how well a model predicts the positive class, or the true positive rate. It is calculated as the ratio of the number of true positives to the total number of positive predictions. A high precision indicates that the model is correctly identifying the positive class.

Recall, on the other hand, is the measure of how well a model predicts the actual class, or the true negative rate. It is calculated as the ratio of the number of true positives to the total number of actual

**Prompt:** Write a Python function that reverses a string.

**Base:** def reverse_string(s):
    return s[::-1]

**Tuned:** Here is a Python function that reverses a string:

```python
def reverse_string(s):
    return s[::-1]
```

This function uses slicing to reverse the string. The `[::-1]` notation means "start at the end of the string and end at position 0, move with the step -1". So, `s[::-1]` will return the reversed string `s` reversed.

**Prompt:** Give three tips for writing a strong resume.

**Base:** 1. **Be Specific and Concise**: A strong resume should be tailored to the job you are applying for. Use specific keywords and phrases that accurately describe your skills and experiences. Avoid using generic language that can be easily interpreted by machines.

2. **Highlight Your Achievements**: Emphasize your accomplishments and achievements that directly relate to the job you are applying for. This will demonstrate your value to the employer and showcase your ability to contribute to the company's success.

3. **Use a Professional Format**: Ensure that your resume is in a professional format that is easy to read and understand. Use

**Tuned:** 1. Keep it concise: A strong resume should be concise and to the point. Avoid using long paragraphs or unnecessary details that do not add value to the job application. Keep it to one page or less, and make sure to highlight the most relevant information.

2. Use bullet points: Bullet points are a great way to organize information and make it easy to read. Use bullet points to break up long paragraphs and make the resume more readable. This also helps to make it easier to highlight key points.

3. Highlight your achievements: A strong resume should highlight your achievements and accomplishments. Make sure to

**Prompt:** What is overfitting in machine learning?

**Base:** Overfitting occurs when a machine learning model is trained on a large dataset and performs well on the training data but poorly on new, unseen data. This is because the model has learned the noise and patterns in the training data, rather than the underlying patterns in the data. As a result, the model may perform well on the training data but poorly on new data, leading to poor generalization performance. Overfitting can be prevented by using techniques such as regularization, cross-validation, and data augmentation.

**Tuned:** Overfitting in machine learning refers to the phenomenon where a model becomes too complex and starts to perform poorly on new, unseen data. This occurs when the model is able to fit the training data too closely, often at the expense of generalization to new data. 

In other words, overfitting happens when a model is trained on a large dataset and then used to make predictions on new, unseen data. The model learns the patterns and relationships in the training data so well that it starts to perform poorly on new data, as it is no longer able to generalize to new situations. 

Over

**Prompt:** List two risks of hallucination in large language models.

**Base:** Large language models (LLMs) are powerful tools that can generate human-like text, but they also have the potential to generate hallucinations. Here are two risks of hallucination in LLMs:

1. **Overfitting**: LLMs are designed to learn from large amounts of data, which can lead to overfitting. This means that the model may become too specialized and not generalize well to new data. Overfitting can result in the model generating hallucinations, as it may learn to predict the next word or phrase based on the patterns in the training data, rather than the

**Tuned:** 1. Misinterpretation: Large language models can sometimes misinterpret the meaning of words or phrases, leading to incorrect or misleading responses. This can result in users being misled or confused, leading to frustration and potential harm.

2. Lack of empathy: Large language models can sometimes lack empathy, leading to responses that are insensitive or insensitive to the user's context or situation. This can result in users feeling misunderstood or unappreciated, leading to frustration and potential harm.

## Caveats
Single run, one seed. The held-out set is small and drawn from the training distribution. Only five prompts were inspected by hand, so the qualitative comparison is indicative, not a benchmark.
