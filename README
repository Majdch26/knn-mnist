# knn-mnist

kNN on MNIST for my Intro to Machine Learning course at Université Jean Monnet (Saint-Étienne), 2026-2027.

kNN, cross-validation, and the data reduction algorithms are written from scratch in NumPy. I only used scikit-learn for PCA and for the models I compared against.

## Results

| Model | Training size | Test accuracy |
|---|---|---|
| kNN, k=4 | 60000 | 97.16% |
| 1-NN | 60000 | 96.91% |
| 1-NN after cleaning + CNN | 4386 | 94.61% |
| 1-NN after cleaning + CNN + PCA (35 comp.) | 4386 | 95.37% |
| SVM (sklearn) | 60000 | 98.69% |
| Random Forest (sklearn) | 60000 | 96.89% |

After reduction, the training set is about 93% smaller and 1-NN predicts about 20x faster. With PCA added, the whole test set (10000 images) runs in around 0.05s.

## What's in the notebook

1. **Choosing k.** I wrote kNN and stratified k-fold cross-validation, ran them on the 60000 training images, and plotted validation accuracy against k. Then I retrained with the best k and evaluated once on the test set.
2. **Data reduction.** First an editing step: the training set is split in two halves that classify each other with 1-NN, and misclassified points are removed until nothing changes. Then Hart's Condensed Nearest Neighbor, which keeps only the points needed to classify the rest correctly. I compared accuracy and prediction time before and after reduction, with and without PCA. There's also a small 2D example to show what each step does.
3. **Comparison.** I compared kNN with an SVM and a Random Forest from scikit-learn.

The report (3 pages, ICML 2026 template) is in `report.pdf`.

## Running it

```bash
git clone https://github.com/<username>/knn-mnist.git
cd knn-mnist
python3 -m venv venv
source venv/bin/activate
pip install notebook numpy matplotlib scikit-learn
```

The data isn't in the repo. Download it from [Kaggle](https://www.kaggle.com/datasets/hojjatk/mnist-dataset) and put these 4 files in a `data/` folder:

```
train-images.idx3-ubyte
train-labels.idx1-ubyte
t10k-images.idx3-ubyte
t10k-labels.idx1-ubyte
```

Then:

```bash
jupyter notebook MNIST_project.ipynb
```

The seed is fixed at 42, so you should get the same numbers. Cross-validation and reduction on the full training set are slow on a laptop, so expect them to take a while.

## References

- Hart, P. E. (1968). The condensed nearest neighbor rule. IEEE Transactions on Information Theory.
- Cover, T. and Hart, P. (1967). Nearest neighbor pattern classification. IEEE Transactions on Information Theory.
- LeCun, Y. et al. (1998). Gradient-based learning applied to document recognition. Proceedings of the IEEE.

Majd Chamas
