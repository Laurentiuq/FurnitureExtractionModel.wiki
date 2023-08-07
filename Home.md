# Furniture Stores Extraction
[Go to code](https://github.com/Laurentiuq/FurnitureExtractionModel)


Objective: Create a model that is able to extract products from Furniture Stores as described by [Veridion](https://soleadify.notion.site/Deeptech-Engineer-Veridion-9c32c5f49b11488b824384adbb94ac3a).

 <img src="https://github.com/Laurentiuq/FurnitureExtractionModel/blob/master/wImages/favicon.png" alt="Logo" width="300" height="300">

* [Data collection and annotation](#data-cleaning-annotation)
* * [Data cleaning](#data-cleaning)
* * [Data annotation](#data-annotation)
* [About the model](#model)
* [Extracted data](#extracted)
* [Web app](#web-app)
* [Mistakes](#mistakes)



<a id="data-cleaning-annotation"></a>
## Data collecting and annotation

For parsing the data from the given list, I used python library BeautifulSoup(bs4). I also saved a file with the working links, so if there would be the case to parse them again, there would be no need to go through all the link list again.

<a id="data-cleaning"></a>
### Data cleaning

For simplicity and in order to extract relevant data to make annotation faster, I only saved data from the \<main\> tag, assuming the fact that we may lose some data (particularly from some websites that don't use a main tag -- most of them do).
Then I removed all the white spaces that are not inside the text, and the consecutive endlines replacing them with only one endline, so the final data that goes for annotation in text line format. All the data for a specific website is saved in a file.

<a id="data-annotation"></a>
### Data annotation
For **data annotation** I used [Doccano](https://github.com/doccano/doccano). As a review I think is a quite good tool considering is free and open source.

The choice was to use the main label '**PRODUCT**' alongside the label '**OTHER**' to make it easier for the model to recognize the entities more effectively. In this step the purpose was to use mainly '**PRODUCT**', as it was the minority class.
Doccano gives as output a .jsonl file that contains the text and the labels by giving the index of the first and last character of each label.

```JSON
{"id": 38328, "text": "Canadian Modern Lounge Chairs - 1519", "label": [[0, 29, "PRODUCT"], [29, 36, "OTHER"]], "Comments": []}
```
 In order to label the rest with 'OTHER' I create a python script that modifies the output from Doccano, and adds to all the unlabeled data the label 'OTHER'. For intercalated labels I did it in Doccano.

A first observation that can be made is that there are not so many tokens with PRODUCT tag:

![Data_dist](https://github.com/Laurentiuq/FurnitureExtractionModel/blob/master/wImages/firstDist.png)


The labeled data consists of the first 50 links, split in 10 files each containing data from approximately 4-5 websites. The first file is a special case.
By making some observations on the data, a pattern is quite visible, product names follow:  _SOME PERSONAL PRONOUN_ - **FURNITURE PRODUCT** - _COLOR/MATERIAL/PRICE_. Also I found this [article](https://www.apartmenttherapy.com/emma-billy-and-144058) confirming the observation and adding some other interesting insides.
The first file with train data is created by combining a list of product names with a name and a material/price. There is also some randomness involved in the process. I avoided creating too much synthetic data so that the model doesn't become too biased.


The distribution looks like this after adding 1000 created products:

![data_dist_after](https://github.com/Laurentiuq/FurnitureExtractionModel/blob/master/wImages/ndDistr.png)


As a detail, if some **PRODUCT** text contained material or color, if they were at the end or the beginning of the text I chose to label them as **OTHER**, but if they were in the interior of the text I let them as PRODUCT. I did this because I thought that it would give the model some more context as most of the products were followed by color or material, but the ones that were in the interior of the sentence seemed more like being part of the name.

Also, the data extracted came in different formats, so I created [Transform and Find Type](https://github.com/Laurentiuq/FurnitureExtractionModel/blob/master/Scripts/transformToFormat.py) to solve the problem.

<a id="model"></a>

## The model
The model I chose was BERT-Uncased for various reasons, to name a few:
1. Bidirectional Context - as seen before usually furniture product names are surrounded by prices, materials, etc. so context from both right and left may be necessary
2. WordPiece Tokenization - some furniture products/names are out-of-vocabulary, and this is where this helps by breaking words into smaller subwords
3. Good for fine-tuning, can be fine-tuned on specific NER datasets, requiring less labeled data for the target task.
4. Popularity, easy to find information and tutorials

[Attention Is All You Need](https://arxiv.org/abs/1706.03762) and [this paper](https://arxiv.org/abs/1810.04805) helped me to better understand how BERT works.

We'll take a look at the model by analyzing some plots.📈
Considering the binary task and the unbalanced data, we'll be monitoring f1 score.


![2e-4 vs. 2e-52](https://github.com/Laurentiuq/FurnitureExtractionModel/blob/master/wImages/1plot.png)
With _blue_ learning rate: **2e-4**, with _gray_: **2e-5**.
There was a slightly improvement for 2e-4 learning rate, on the dataset without generated data.



Now, let's take a look on how the model behaves with the new data:
![image3](https://github.com/Laurentiuq/FurnitureExtractionModel/blob/master/wImages/3plot.png)
In the above plot _purple_ is for the model with new data, _blue_ for the model with initial dataset(lr=2e-4 for both). **Too good to be true? Probably**.🙃


In order to have a better look at the metrics, we'll compare the model performance on _real world data_, for this I used the new generated data only for training and not for validation. In order to achieve this I turned off shuffle and shuffled only train data which also affects the initial model, so we'll compare both with only train dataset shuffled.

![image4](https://github.com/Laurentiuq/FurnitureExtractionModel/blob/master/wImages/4plot.png)
We have with _blue_, the model with generated data, and with _red_, the one without(both with lr: 2e-4). Still looks like the generated data adds some good amount of improvement.🙃


Trying different learning rates I came across this:

![image5](https://github.com/Laurentiuq/FurnitureExtractionModel/blob/master/wImages/5plot.png)
_Purple_ without synthetic data, _yellow_ with synthetic data.
That's more like it. Seems like going back to 2e-5 learning rate improved both the model with synthetic data and the one without (considering we only shuffled train data). Either way, an interesting observation is that not shuffling decreases the f1 for both models (from ~0.75, with all data shuffled, to ~0.50 without).


A final review:
![2plotBoth](https://github.com/Laurentiuq/FurnitureExtractionModel/blob/master/wImages/2plotBoth.png)

Now that we have an overview about how the synthetic data affects our model we can continue training it. The final model achieved a max f1 score of 0.944 with the synthetic data used for validation also and shuffle set to True for all the dataset.


Used parameters:
``` python
learning_rate=2e-4,
per_device_train_batch_size=16,
per_device_eval_batch_size=16,
num_train_epochs=7,
weight_decay=0.01
```
![image7](https://github.com/Laurentiuq/FurnitureExtractionModel/blob/master/wImages/7plot.png)
![image8](https://github.com/Laurentiuq/FurnitureExtractionModel/blob/master/wImages/8plot.png)

<a id="extracted"></a>
### Extracted data
For the extracted data from the remaining links: [Extracted Data](https://github.com/Laurentiuq/FurnitureExtractionModel/blob/master/extractedData.csv)

<a id="web-app"></a>
I also created a web app that shows a pie chart with the number of most common objects in the previous processed data. It also can take a link and give a list with the furniture products found on that website alongside with a pie chart. For the charts I used [React Google Charts](https://www.react-google-charts.com/). The app uses React for front-end and Flask for back-end. The docker image is uploaded on docker hub.


```
docker pull omideer/furniture-extraction
```
To open it:
```
docker run -p 5000:5000 -e PORT=5000 omideer/furniture_extraction
```
```
http://localhost:5000/
```
(it takes about ~30s to start)


The code is available in this [repo](https://github.com/Laurentiuq/FurnitureExtractionApp).


![web-app-img](https://github.com/Laurentiuq/FurnitureExtractionModel/blob/master/wImages/webApp.png)
Unfortunately, some websites are blocking Python requests, probably to avoid scrapers.


<a id="mistakes"></a>
## Mistakes

1. The first mistake is that I didn't saved the website link in some form with the data parsed from it, so that I may know from which link it came. (Even though I parsed them in order and the file name helps _text_content_1_,  so that I can associate the order from the working links file with the number in the file name, but in order to avoid any discrepancy and favor scalability it would've been better to save the link with the data).
2. In the first instance I tried to annotate data with both labels (OTHER and PRODUCT) which cost me some time.
3. I started training the model without fully understanding how it works, I could've also save some time from not trying things that were obviously NOT going to improve the metrics.

## What I would've done different:
* Fine-tune more the synthetic data creation and focus less on manual annotation.
* Use more than one line of text from the page, so that it has more context (maybe also keeping the html tags).
* Use more than two labels, as observed before, color, price, material and others are directly linked with furniture products. I think using more labels would improve the context by having a broader knowledge graph.
* Experimenting with different models.

# Links that helped:
https://medium.com/@andrewmarmon/fine-tuned-named-entity-recognition-with-hugging-face-bert-d51d4cb3d7b5


https://towardsdatascience.com/bert-explained-state-of-the-art-language-model-for-nlp-f8b21a9b6270


https://arxiv.org/abs/1706.03762


https://arxiv.org/abs/1810.04805


https://www.youtube.com/watch?v=xI0HHN5XKDo&ab_channel=CodeEmporium


https://stackoverflow.com/questions/51079373/automatically-save-tensorboard-like-plot-of-loss-to-image-file


+ Others + ChatGPT + Bard






 
