library(ggplot2)
library(dplyr)

plot_train <- function(shot, num_class){
  # read
  dense_csv <- paste0("raw/dense_", shot, "_", num_class, "_train.csv")
  seres_csv <- paste0("raw/seres_", shot, "_", num_class, "_train.csv")
  swin_csv  <- paste0("raw/swin_", shot, "_", num_class, "_train.csv")
  dense_stats <- read.csv(dense_csv)
  seres_stats <- read.csv(seres_csv)
  swin_stats <- read.csv(swin_csv)
  
  # concatenate
  dense_stats <- dense_stats |> mutate(model="dense")
  seres_stats <- seres_stats |> mutate(model="seres")
  swin_stats <- swin_stats |> mutate(model="swin")
  combined_stats <- rbind(dense_stats, seres_stats, swin_stats)
  
  # training loss plots
  ggplot(combined_stats, aes(x=epoch, y=train_loss, color=model)) +
    geom_line(size = 0.5) +
    geom_point(size = 0.75) + 
    scale_x_continuous(breaks = seq(0, 3, by = 0.5)) +
    labs(x = "Epoch", y = "Training loss", color = "") +
    theme_bw() +
    theme(axis.title = element_text(size = 14), axis.text = element_text(size = 11), legend.text = element_text(size = 14)) +
    theme(legend.position = "top", aspect.ratio = 1/1.618)
}

shots = c("seen", "unseen", "unseen", "unseen")
num_classes = c("0001", "0492", "0984", "1476")

shot = shots[4]
num_class = num_classes[4]

plot_train(shot, num_class)