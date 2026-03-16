install.packages("tm")
install.packages("caret")
install.packages("e1071")
install.packages("dplyr")
install.packages("wordcloud")
library(tm)
library(caret)
library(e1071)
library(dplyr)
library(wordcloud)
fake <- read.csv("Fake.csv")
true <- read.csv("True.csv")
fake$label <- "FAKE"
true$label <- "REAL"
news <- rbind(fake, true)
set.seed(123)
news_sample <- news[sample(nrow(news), 5000), ]
news_data <- news_sample[,c("text","label")]
news_data$label <- as.factor(news_data$label)
corpus <- VCorpus(VectorSource(news_data$text))
corpus <- tm_map(corpus, content_transformer(tolower))
corpus <- tm_map(corpus, removePunctuation)
corpus <- tm_map(corpus, removeNumbers)
corpus <- tm_map(corpus, removeWords, stopwords("english"))
corpus <- tm_map(corpus, stripWhitespace)
dtm <- DocumentTermMatrix(corpus)
dtm <- removeSparseTerms(dtm,0.99)
dtm_matrix <- as.data.frame(as.matrix(dtm))
dtm_matrix$label <- news_data$label
set.seed(123)
trainIndex <- createDataPartition(dtm_matrix$label,
                                  p=0.8,
                                  list=FALSE)

train <- dtm_matrix[trainIndex,]
test <- dtm_matrix[-trainIndex,]
model <- naiveBayes(label~., data=train)
pred <- predict(model, test)
confusionMatrix(pred, test$label)
wordcloud(corpus,
          max.words=100,
          random.order=FALSE)
label_count <- table(news_data$label)
barplot(label_count,
        main = "Distribution of Fake vs Real News",
        xlab = "News Type",
        ylab = "Number of Articles")
news_length <- nchar(news_data$text)
hist(news_length,
     main = "Distribution of News Article Length",
     xlab = "Number of Characters in Article",
     ylab = "Frequency")
cm <- table(Predicted = pred, Actual = test$label)
barplot(cm,
        beside = TRUE,
        main = "Confusion Matrix Visualization",
        xlab = "Actual Class",
        ylab = "Number of Predictions",
        legend = rownames(cm))
