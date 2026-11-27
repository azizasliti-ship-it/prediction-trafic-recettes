################################################################################
# PROJET : Prédire un trafic élevé sur le site de recettes
# Cours  : Classification, prédiction et régression (C. Schluter)
# Données: data/recipe_site_traffic_2212.csv
#
# Plan du script (il suit les 7 tâches du sujet)
#   0. Préparation : packages, dossiers, fonctions
#   1. Nettoyage des données (data wrangling)
#   2. Analyse exploratoire (EDA)
#   3. Découpage train / test et validation croisée 10 folds
#   4. LPM et Logit : effets marginaux et importance des variables
#   5. Arbre de classification (complément) et Random Forest
#   6. Prédictions sur le test : matrices de confusion, ROC, AUC
#   7. Chiffres utiles pour interpréter le modèle retenu
#
# Comment lancer le script
#   Ouvrir le fichier "projet_trafic.Rproj" (double clic) puis lancer ce script.
#   Le dossier de travail est alors le dossier du projet et les chemins
#   relatifs ("data/...", "output/...") fonctionnent tout seuls.
################################################################################


# ==============================================================================
# 0. PRÉPARATION
# ==============================================================================

# ---- 0.1 Packages ------------------------------------------------------------
# Tâche répétitive : vérifier qu'un package est installé puis le charger.
# On écrit donc une fonction qui le fait pour toute une liste de packages.
charger_packages <- function(packages) {
  for (p in packages) {
    if (!requireNamespace(p, quietly = TRUE)) {
      install.packages(p)
    }
    library(p, character.only = TRUE)
  }
}

# Attention à l'ordre : mfx charge le package MASS qui a sa propre fonction select().
# On charge donc tidyverse en dernier pour que select() soit bien celle de dplyr.
charger_packages(c(
  "gridExtra",   # grid.arrange : plusieurs graphiques sur une même page
  "stargazer",   # tableaux de régression
  "mfx",         # effets marginaux du logit (logitmfx)
  "rsample",     # initial_split et vfold_cv
  "caret",       # confusionMatrix, trainControl, train
  "yardstick",   # roc_curve et roc_auc
  "rpart",       # arbres de classification
  "rpart.plot",  # dessin des arbres
  "ranger",      # Random Forest
  "tidyverse"    # manipulation des données et graphiques (ggplot2)
))

# ---- 0.2 Dossiers ------------------------------------------------------------
# Tâche répétitive : créer un dossier s'il n'existe pas encore.
creer_dossier <- function(chemin) {
  if (!dir.exists(chemin)) {
    dir.create(chemin, recursive = TRUE)
    cat("Dossier créé :", chemin, "\n")
  }
}

dossier_data     <- "data"             # la base de données brute
dossier_figures  <- "output/figures"   # tous les graphiques
dossier_tableaux <- "output/tableaux"  # tous les tableaux de résultats

creer_dossier(dossier_data)
creer_dossier(dossier_figures)
creer_dossier(dossier_tableaux)

# ---- 0.3 Fonctions pour enregistrer les résultats ----------------------------
# Enregistrer un graphique ggplot dans le dossier des figures.
sauver_figure <- function(graphique, nom, largeur = 8, hauteur = 5) {
  ggsave(file.path(dossier_figures, paste0(nom, ".png")),
         plot = graphique, width = largeur, height = hauteur, dpi = 300)
}

# Enregistrer un tableau (data.frame) dans le dossier des tableaux.
sauver_tableau <- function(tableau, nom) {
  write_csv(as_tibble(tableau), file.path(dossier_tableaux, paste0(nom, ".csv")))
}

# ---- 0.4 Réglages généraux ---------------------------------------------------
graine <- 2453                         # graine aléatoire (résultats reproductibles)
coeurs <- parallel::detectCores()      # pour ranger en mode parallèle
theme_set(theme_bw())                  # même thème pour tous les graphiques
couleurs_trafic <- c("Low" = "#E69F00", "High" = "#0072B2")


# ==============================================================================
# 1. NETTOYAGE DES DONNÉES (tâche 1)
# ==============================================================================

# ---- 1.1 Lecture -------------------------------------------------------------
# La base doit être dans le dossier "data".
trafic_brut <- read_csv(file.path(dossier_data, "recipe_site_traffic_2212.csv"))
glimpse(trafic_brut)

# ---- 1.2 Contrôle de validité des données brutes -----------------------------
# Tâche répétitive : compter les valeurs manquantes de chaque colonne.
compter_manquants <- function(donnees) {
  donnees %>%
    summarise(across(everything(), ~ sum(is.na(.x)))) %>%
    pivot_longer(everything(), names_to = "variable", values_to = "nb_manquants") %>%
    mutate(part = round(nb_manquants / nrow(donnees), 3))
}

manquants_brut <- compter_manquants(trafic_brut)
print(manquants_brut)
sauver_tableau(manquants_brut, "01_valeurs_manquantes_brut")

# Les modalités des variables qualitatives : on regarde ce qu'elles contiennent.
trafic_brut %>% count(category)       # 11 modalités alors que le sujet en annonce 10
trafic_brut %>% count(servings)       # "4 as a snack" et "6 as a snack" : texte parasite
trafic_brut %>% count(high_traffic)   # "High" ou NA : NA veut dire trafic non élevé

# L'identifiant est-il bien unique ?
cat("Identifiants en double :", sum(duplicated(trafic_brut$recipe)), "\n")

# ---- 1.3 Recodage ------------------------------------------------------------
variables_nutrition <- c("calories", "carbohydrate", "sugar", "protein")

trafic <- trafic_brut %>%
  mutate(
    # servings : on garde seulement le nombre ("4 as a snack" devient 4)
    servings = parse_number(servings),
    # category : "Chicken Breast" n'est pas dans la liste du sujet, on le range dans "Chicken"
    category = ifelse(category == "Chicken Breast", "Chicken", category),
    category = factor(category),
    # réponse : NA veut dire que le trafic n'était pas élevé
    high_num     = ifelse(is.na(high_traffic), 0, 1),            # version 0/1 (LPM, Logit)
    high_traffic = factor(high_num, levels = c(0, 1),
                          labels = c("Low", "High")),             # version facteur (arbres, RF)
    # indicateur de ligne incomplète (utile pour la question sur les manquants)
    incomplet = ifelse(is.na(calories), 1, 0)
  )

# Contrôles après recodage
levels(trafic$category)               # 10 catégories comme dans le sujet
table(trafic$servings)                # 1, 2, 4 ou 6
summary(trafic[, variables_nutrition])  # pas de valeur négative ; distributions très étalées

# Les 4 variables de nutrition manquent toujours ensemble (52 lignes).
trafic %>% count(is.na(calories), is.na(carbohydrate), is.na(sugar), is.na(protein))

# ---- 1.4 Valeurs manquantes : est-ce que les supprimer déforme le résultat ? --
# Tâche répétitive : nombre de recettes et part de trafic élevé par groupe.
# On réutilise cette fonction dans l'exploration.
part_high <- function(donnees, groupe) {
  donnees %>%
    group_by({{ groupe }}) %>%
    summarise(n = n(), part_high = mean(high_num), .groups = "drop")
}

# (a) Les lignes incomplètes ont-elles plus souvent un trafic élevé ?
comparaison_manquants <- part_high(trafic, incomplet)
print(comparaison_manquants)
test_manquants <- prop.test(table(trafic$incomplet, trafic$high_traffic)[, c("High", "Low")])
print(test_manquants)

# (b) Dans quelles catégories se trouvent les lignes incomplètes ?
manquants_par_categorie <- trafic %>%
  group_by(category) %>%
  summarise(n = n(), nb_incomplets = sum(incomplet),
            part_incomplets = round(mean(incomplet), 3), .groups = "drop")
print(manquants_par_categorie)

# (c) On supprime les lignes incomplètes (comme dans le cours avec Age pour le Titanic).
trafic_complet <- trafic %>% filter(incomplet == 0) %>% select(-incomplet)

# (d) La part de trafic élevé avant et après suppression
effet_suppression <- tibble(
  base      = c("Avant suppression", "Après suppression"),
  n         = c(nrow(trafic), nrow(trafic_complet)),
  part_high = c(mean(trafic$high_num), mean(trafic_complet$high_num))
)
print(effet_suppression)

sauver_tableau(comparaison_manquants,   "02_part_high_selon_incomplet")
sauver_tableau(manquants_par_categorie, "03_manquants_par_categorie")
sauver_tableau(effet_suppression,       "04_effet_suppression")

# La part de trafic élevé par catégorie avant et après suppression
effet_par_categorie <- left_join(
  part_high(trafic, category)         %>% rename(n_avant = n, part_avant = part_high),
  part_high(trafic_complet, category) %>% rename(n_apres = n, part_apres = part_high),
  by = "category"
)
print(effet_par_categorie)
sauver_tableau(effet_par_categorie, "05_effet_suppression_par_categorie")


# ==============================================================================
# 2. ANALYSE EXPLORATOIRE (tâche 2)
# ==============================================================================

# ---- 2.1 La réponse ----------------------------------------------------------
trafic_complet %>% count(high_traffic) %>% mutate(part = n / sum(n))

# ---- 2.2 Variables quantitatives : densités selon le trafic ------------------
# Tâche répétitive : le même graphique de densité pour chaque variable de nutrition.
# Les distributions sont très étalées à droite donc on met l'axe en échelle log.
graph_densite <- function(donnees, variable) {
  ggplot(donnees, aes(x = .data[[variable]] + 0.01, fill = high_traffic)) +
    geom_density(alpha = 0.5) +
    scale_x_log10() +
    scale_fill_manual(values = couleurs_trafic, name = "Trafic") +
    labs(x = paste(variable, "(échelle log)"), y = "Densité", title = variable)
}

graphs_densite <- map(variables_nutrition, ~ graph_densite(trafic_complet, .x))
fig_densites   <- grid.arrange(grobs = graphs_densite, ncol = 2)
sauver_figure(fig_densites, "01_densites_nutrition", largeur = 10, hauteur = 7)

# Tableau qui accompagne les densités : médiane et moyenne selon le trafic
stats_nutrition <- trafic_complet %>%
  group_by(high_traffic) %>%
  summarise(across(all_of(variables_nutrition),
                   list(mediane = median, moyenne = mean)), .groups = "drop")
print(as.data.frame(stats_nutrition))
sauver_tableau(stats_nutrition, "06_stats_nutrition_par_trafic")

# ---- 2.3 Variables qualitatives : diagrammes en barres -----------------------
# Tâche répétitive : part de trafic élevé pour chaque modalité d'une variable.
graph_barres <- function(donnees, variable, titre, trier = TRUE) {
  resume <- part_high(donnees, .data[[variable]]) %>%
    rename(modalite = 1) %>%
    mutate(modalite = factor(modalite))
  if (trier) resume <- resume %>% mutate(modalite = fct_reorder(modalite, part_high))
  ggplot(resume, aes(x = modalite, y = part_high)) +
    geom_col(fill = couleurs_trafic["High"]) +
    geom_hline(yintercept = mean(donnees$high_num), linetype = "dashed") +
    geom_text(aes(label = paste0(round(100 * part_high), "% (n=", n, ")")),
              hjust = -0.05, size = 3) +
    coord_flip() +
    scale_y_continuous(labels = scales::percent, limits = c(0, 1.25),
                       breaks = seq(0, 1, 0.25)) +
    labs(x = "", y = "Part de recettes à trafic élevé", title = titre)
}

fig_categorie <- graph_barres(trafic_complet, "category", "Trafic élevé selon la catégorie")
fig_servings  <- graph_barres(trafic_complet, "servings", "Trafic élevé selon le nombre de parts",
                              trier = FALSE)
sauver_figure(fig_categorie, "02_barres_categorie")
sauver_figure(fig_servings,  "03_barres_servings", hauteur = 3.5)

sauver_tableau(part_high(trafic_complet, category) %>% arrange(part_high), "07_part_high_par_categorie")
sauver_tableau(part_high(trafic_complet, servings), "08_part_high_par_servings")


# ==============================================================================
# 3. DÉCOUPAGE TRAIN / TEST ET VALIDATION CROISÉE (tâche 3)
# ==============================================================================

# ---- 3.1 Découpage 70 / 30 ---------------------------------------------------
# strata garde la même part de trafic élevé dans les deux échantillons.
set.seed(graine)
decoupage <- initial_split(trafic_complet, prop = 0.7, strata = high_traffic)
train <- training(decoupage)
test  <- testing(decoupage)

bind_rows(part_high(train, high_traffic) %>% mutate(echantillon = "train"),
          part_high(test,  high_traffic) %>% mutate(echantillon = "test")) %>%
  group_by(echantillon) %>% mutate(part = n / sum(n)) %>% select(echantillon, high_traffic, n, part)

# ---- 3.2 Les 10 folds de la validation croisée -------------------------------
# On découpe seulement le train. Le test ne sert qu'à la toute fin (tâche 6).
set.seed(graine)
folds <- vfold_cv(train, v = 10, strata = high_traffic)
folds

# ---- 3.3 La formule commune à tous les modèles -------------------------------
# Version 0/1 de la réponse pour le LPM et le Logit, version facteur pour arbre et RF.
variables_explicatives <- c(variables_nutrition, "servings", "category")
formule_num <- reformulate(variables_explicatives, response = "high_num")
formule_fac <- reformulate(variables_explicatives, response = "high_traffic")

# ---- 3.4 Une fonction "ajuster puis prédire" par modèle ----------------------
# Chaque fonction reçoit des données d'estimation et des données à prédire.
# Elle renvoie la probabilité prédite de trafic élevé.
# On s'en sert deux fois : dans la validation croisée puis sur le test.
proba_lpm <- function(donnees_estimation, donnees_prediction) {
  modele <- lm(formule_num, data = donnees_estimation)
  as.numeric(predict(modele, donnees_prediction))
}

proba_logit <- function(donnees_estimation, donnees_prediction) {
  modele <- glm(formule_num, data = donnees_estimation, family = "binomial")
  as.numeric(predict(modele, donnees_prediction, type = "response"))
}

proba_arbre <- function(donnees_estimation, donnees_prediction, cp = 0.01) {
  modele <- rpart(formule_fac, data = donnees_estimation, method = "class", cp = cp)
  as.numeric(predict(modele, donnees_prediction, type = "prob")[, "High"])
}

proba_rf <- function(donnees_estimation, donnees_prediction, mtry = 2) {
  modele <- ranger(formule_fac, data = donnees_estimation, mtry = mtry,
                   num.threads = coeurs, importance = "impurity", probability = TRUE)
  as.numeric(predict(modele, donnees_prediction)$predictions[, "High"])
}

# ---- 3.5 Les mesures de performance ------------------------------------------
# Tâche répétitive : à partir de la vérité et des probabilités prédites,
# calculer l'accuracy, la sensibilité, la spécificité et l'AUC.
# Le seuil de classement est 0.5 comme dans le cours.
mesurer_performance <- function(verite, proba, seuil = 0.5) {
  classe <- factor(ifelse(proba > seuil, "High", "Low"), levels = c("Low", "High"))
  tibble(
    accuracy    = mean(classe == verite),
    sensibilite = sum(classe == "High" & verite == "High") / sum(verite == "High"),
    specificite = sum(classe == "Low"  & verite == "Low")  / sum(verite == "Low"),
    auc         = roc_auc_vec(truth = verite, estimate = proba, event_level = "second")
  )
}

# ---- 3.6 La validation croisée générique -------------------------------------
# Tâche répétitive : pour chaque fold, estimer sur la partie "analysis",
# prédire la partie "assessment", mesurer la performance puis faire la moyenne.
# fonction_proba est une des fonctions de 3.4. Les "..." passent le paramètre
# de réglage (mtry pour la RF, cp pour l'arbre).
valider_croise <- function(folds, fonction_proba, ...) {
  resultats <- map_dfr(folds$splits, function(un_split) {
    donnees_analysis   <- analysis(un_split)
    donnees_assessment <- assessment(un_split)
    proba <- fonction_proba(donnees_analysis, donnees_assessment, ...)
    mesurer_performance(donnees_assessment$high_traffic, proba)
  })
  resultats %>% summarise(across(everything(), mean))
}


# ==============================================================================
# 4. LPM ET LOGIT (tâche 4)
# ==============================================================================

# ---- 4.1 Estimation sur le train ---------------------------------------------
modele_lpm    <- lm(formule_num,  data = train)
modele_logit  <- glm(formule_num, data = train, family = "binomial")
# Le Probit vu en cours sert ici de contrôle : mêmes signes que le Logit ?
modele_probit <- glm(formule_num, data = train, family = binomial(link = "probit"))

stargazer(modele_lpm, modele_logit, modele_probit,
          dep.var.caption = "", dep.var.labels = "",
          omit.table.layout = "n", star.cutoffs = NA, keep.stat = c("n"), no.space = TRUE,
          header = FALSE, column.labels = c("LPM", "Logit", "Probit"),
          title = "Trafic élevé", type = "text",
          out = file.path(dossier_tableaux, "09_regressions.txt"))

# ---- 4.2 Effets marginaux ----------------------------------------------------
# LPM : l'effet marginal est le coefficient lui-même.
# Logit : l'effet dépend de l'individu. On le calcule de deux façons (cours) :
#   - pour l'individu de référence (variables à leur moyenne), atmean = TRUE
#   - en moyenne sur tous les individus, atmean = FALSE
em_logit_reference <- logitmfx(formule_num, data = train, atmean = TRUE)
em_logit_moyen     <- logitmfx(formule_num, data = train, atmean = FALSE)
em_logit_moyen

resume_lpm <- summary(modele_lpm)$coefficients[-1, ]   # on enlève la constante

effets_marginaux <- tibble(
  variable        = rownames(resume_lpm),
  lpm             = resume_lpm[, "Estimate"],
  logit_reference = em_logit_reference$mfxest[, "dF/dx"],
  logit_moyen     = em_logit_moyen$mfxest[, "dF/dx"],
  t_lpm           = resume_lpm[, "t value"],
  z_logit         = em_logit_moyen$mfxest[, "z"]
)
print(effets_marginaux, digits = 3)
sauver_tableau(effets_marginaux, "10_effets_marginaux")

# Vérification à la main de l'effet marginal moyen d'une variable continue (cours) :
# coefficient x moyenne de G'(indice) avec G'(z) = exp(z) / (1 + exp(z))^2
derivee_G <- function(z) exp(z) / (1 + exp(z))^2
indice    <- predict(modele_logit, train, type = "link")
c(manuel = unname(coefficients(modele_logit)["protein"] * mean(derivee_G(indice))),
  mfx    = em_logit_moyen$mfxest["protein", "dF/dx"])

# Contrôle à la main pour la variable category.
# logitmfx traite chaque indicatrice de catégorie comme une variable 0/1 séparée :
# il la passe de 0 à 1 sans remettre les autres indicatrices à 0. Pour une variable
# à 10 modalités, ce n'est pas exactement le passage de "Beverages" à la catégorie.
# On calcule donc aussi l'effet discret exact : on met toutes les recettes dans la
# catégorie voulue, puis toutes dans la référence (Beverages), et on compare les
# probabilités prédites moyennes.
effet_discret_categorie <- function(modele, donnees, modalite, reference = "Beverages") {
  proba_si <- function(m) {
    donnees_modifiees <- donnees %>%
      mutate(category = factor(m, levels = levels(donnees$category)))
    mean(predict(modele, donnees_modifiees, type = "response"))
  }
  proba_si(modalite) - proba_si(reference)
}

autres_categories <- setdiff(levels(train$category), "Beverages")
effets_categorie <- tibble(
  category          = autres_categories,
  lpm               = coefficients(modele_lpm)[paste0("category", autres_categories)],
  logit_mfx_moyen   = em_logit_moyen$mfxest[paste0("category", autres_categories), "dF/dx"],
  logit_exact_moyen = map_dbl(autres_categories,
                              ~ effet_discret_categorie(modele_logit, train, .x))
)
print(effets_categorie, digits = 3)
sauver_tableau(effets_categorie, "10b_effets_categorie_controle")

# ---- 4.3 Importance des variables : les t des effets marginaux ---------------
# Tâche répétitive : le même diagramme en barres d'importance pour chaque modèle
# (LPM, Logit, arbre, RF). L'entrée est un tableau avec variable et importance.
graph_importance <- function(tableau, titre, axe = "Score d'importance") {
  ggplot(tableau, aes(x = reorder(variable, importance), y = importance)) +
    geom_col(fill = couleurs_trafic["High"]) +
    coord_flip() +
    labs(x = "", y = axe, title = titre)
}

importance_lpm   <- effets_marginaux %>% transmute(variable, importance = abs(t_lpm))
importance_logit <- effets_marginaux %>% transmute(variable, importance = abs(z_logit))

fig_importance_reg <- grid.arrange(
  graph_importance(importance_lpm,   "LPM",   "|t| de l'effet marginal"),
  graph_importance(importance_logit, "Logit", "|z| de l'effet marginal moyen"),
  ncol = 2)
sauver_figure(fig_importance_reg, "04_importance_lpm_logit", largeur = 10, hauteur = 5)

# ---- 4.4 Validation croisée 10 folds du LPM et du Logit ----------------------
set.seed(graine)
cv_lpm   <- valider_croise(folds, proba_lpm)
cv_logit <- valider_croise(folds, proba_logit)


# ==============================================================================
# 5. ARBRE DE CLASSIFICATION ET RANDOM FOREST (tâche 5)
# ==============================================================================

# ---- 5.1 Arbre de classification (complément vu en cours) --------------------
# L'arbre n'est pas demandé dans le sujet. Il aide à comprendre la Random Forest
# qui est une moyenne de nombreux arbres.
set.seed(graine)
arbre_complet <- rpart(formule_fac, data = train, method = "class",
                       control = rpart.control(cp = 0.001))
printcp(arbre_complet)   # rpart fait déjà une validation croisée 10 folds (xerror)

# Tâche répétitive : enregistrer un graphique fait avec les fonctions de base de R.
sauver_figure_base <- function(nom, code_graphique, largeur = 8, hauteur = 5) {
  png(file.path(dossier_figures, paste0(nom, ".png")),
      width = largeur, height = hauteur, units = "in", res = 300)
  code_graphique          # le graphique est dessiné ici (évaluation paresseuse)
  invisible(dev.off())
}

sauver_figure_base("05_arbre_choix_cp", plotcp(arbre_complet))

# Élagage : on garde le cp qui donne la plus petite erreur de validation croisée.
table_cp   <- as_tibble(arbre_complet$cptable)
cp_optimal <- table_cp$CP[which.min(table_cp$xerror)]
arbre_elague <- prune(arbre_complet, cp = cp_optimal)
sauver_tableau(table_cp, "11_arbre_table_cp")
sauver_figure_base("06_arbre_elague", rpart.plot(arbre_elague))

importance_arbre <- tibble(variable   = names(arbre_elague$variable.importance),
                           importance = arbre_elague$variable.importance)

set.seed(graine)
cv_arbre <- valider_croise(folds, proba_arbre, cp = cp_optimal)

# ---- 5.2 Random Forest : choix de mtry par validation croisée (rsample) ------
# mtry est le nombre de variables tirées au hasard à chaque coupure.
# On a 6 variables explicatives donc on essaie mtry = 1, ..., 6.
# La fonction valider_croise fait tout le travail pour chaque valeur de mtry.
grille_mtry <- 1:length(variables_explicatives)

set.seed(graine)
resultats_mtry <- map_dfr(grille_mtry, function(m) {
  valider_croise(folds, proba_rf, mtry = m) %>% mutate(mtry = m, .before = 1)
})
print(resultats_mtry)
sauver_tableau(resultats_mtry, "12_rf_choix_mtry")

fig_mtry <- resultats_mtry %>%
  select(mtry, accuracy, auc) %>%
  pivot_longer(-mtry, names_to = "mesure", values_to = "valeur") %>%
  ggplot(aes(x = mtry, y = valeur, color = mesure)) +
  geom_point() + geom_line() +
  scale_colour_manual(name = "Mesure (CV 10 folds)",
                      values = c("accuracy" = "blue", "auc" = "red")) +
  scale_x_continuous(breaks = grille_mtry) +
  labs(y = "", title = "Random Forest : choix de mtry") +
  theme(legend.position = "top")
sauver_figure(fig_mtry, "07_rf_choix_mtry", largeur = 7, hauteur = 4.5)

# On retient le mtry qui maximise l'AUC (comme dans le cours).
mtry_optimal <- resultats_mtry$mtry[which.max(resultats_mtry$auc)]
cv_rf        <- resultats_mtry %>% filter(mtry == mtry_optimal) %>% select(-mtry)
cat("mtry retenu (AUC maximale) :", mtry_optimal, "\n")

# ---- 5.3 Même recherche avec caret (contrôle) --------------------------------
# caret cache toute la boucle. Le critère est ici l'accuracy (AUC non disponible).
# On donne x et y séparément pour que category reste une seule variable.
controle_cv <- trainControl(method = "cv", number = 10)
grille_caret <- expand.grid(mtry = grille_mtry, splitrule = "gini", min.node.size = 1)

set.seed(graine)
rf_caret <- train(x = as.data.frame(train[, variables_explicatives]),
                  y = train$high_traffic,
                  method = "ranger", metric = "Accuracy",
                  trControl = controle_cv, tuneGrid = grille_caret,
                  num.threads = coeurs)
print(rf_caret)
sauver_tableau(rf_caret$results, "13_rf_caret")

# ---- 5.4 Le modèle RF final et l'importance des variables --------------------
set.seed(graine)
modele_rf <- ranger(formule_fac, data = train, mtry = mtry_optimal,
                    num.threads = coeurs, importance = "impurity", probability = TRUE)
print(modele_rf)

importance_rf <- tibble(variable   = names(modele_rf$variable.importance),
                        importance = modele_rf$variable.importance) %>%
  arrange(desc(importance))
print(importance_rf)
sauver_tableau(importance_rf, "14_rf_importance")

fig_importance_arbres <- grid.arrange(
  graph_importance(importance_arbre, "Arbre élagué"),
  graph_importance(importance_rf,    "Random Forest"),
  ncol = 2)
sauver_figure(fig_importance_arbres, "08_importance_arbre_rf", largeur = 10, hauteur = 4)

# ---- 5.5 Bilan de la validation croisée (sur le train) -----------------------
bilan_cv <- bind_rows(
  cv_lpm   %>% mutate(modele = "LPM"),
  cv_logit %>% mutate(modele = "Logit"),
  cv_arbre %>% mutate(modele = "Arbre"),
  cv_rf    %>% mutate(modele = "Random Forest")
) %>% select(modele, everything())
print(bilan_cv)
sauver_tableau(bilan_cv, "15_bilan_validation_croisee")


# ==============================================================================
# 6. PRÉDICTIONS SUR LE TEST ET COMPARAISON DES MODÈLES (tâche 6)
# ==============================================================================

# ---- 6.1 Probabilités prédites sur le test -----------------------------------
# Les modèles sont estimés sur tout le train puis appliqués au test.
predictions_test <- tibble(
  high_traffic    = test$high_traffic,
  LPM             = as.numeric(predict(modele_lpm, test)),
  Logit           = as.numeric(predict(modele_logit, test, type = "response")),
  `Random Forest` = as.numeric(predict(modele_rf, test)$predictions[, "High"]),
  Arbre           = as.numeric(predict(arbre_elague, test, type = "prob")[, "High"])
)

# Le problème du LPM vu en cours : des probabilités hors de [0, 1]
cat("Probabilités LPM hors de [0,1] sur le test :",
    sum(predictions_test$LPM < 0 | predictions_test$LPM > 1), "\n")

# ---- 6.2 Une fonction qui évalue un modèle de A à Z --------------------------
# Tâche répétitive : pour chaque modèle on veut la matrice de confusion,
# les mesures de performance et la courbe ROC. La fonction renvoie les trois.
evaluer_modele <- function(nom_modele, verite, proba, seuil = 0.5) {
  classe <- factor(ifelse(proba > seuil, "High", "Low"), levels = c("Low", "High"))
  confusion <- confusionMatrix(classe, verite, positive = "High")
  mesures <- mesurer_performance(verite, proba, seuil) %>%
    mutate(modele = nom_modele,
           precision = unname(confusion$byClass["Pos Pred Value"])) %>%
    select(modele, accuracy, sensibilite, specificite, precision, auc)
  roc <- roc_curve(tibble(verite = verite, proba = proba),
                   truth = verite, proba, event_level = "second") %>%
    mutate(modele = nom_modele)
  list(confusion = confusion, mesures = mesures, roc = roc)
}

noms_modeles <- c("LPM", "Logit", "Random Forest", "Arbre")
evaluations  <- map(noms_modeles, function(nom) {
  evaluer_modele(nom, predictions_test$high_traffic, predictions_test[[nom]])
})
names(evaluations) <- noms_modeles

# ---- 6.3 Matrices de confusion -----------------------------------------------
for (nom in noms_modeles) {
  cat("\n=====", nom, "=====\n")
  print(evaluations[[nom]]$confusion$table)
}
evaluations[["Logit"]]$confusion          # la sortie complète de caret pour un modèle

matrices_confusion <- map_dfr(noms_modeles, function(nom) {
  as_tibble(evaluations[[nom]]$confusion$table) %>% mutate(modele = nom, .before = 1)
})
sauver_tableau(matrices_confusion, "16_matrices_confusion_test")

# ---- 6.4 Tableau comparatif --------------------------------------------------
comparaison_test <- map_dfr(evaluations, "mesures")
print(comparaison_test)
sauver_tableau(comparaison_test, "17_comparaison_test")

# Le point de repère : toujours prédire "High" (taux sans information)
cat("Part de High dans le test :", round(mean(test$high_num), 3), "\n")

# ---- 6.5 Courbes ROC ---------------------------------------------------------
courbes_roc <- map_dfr(evaluations, "roc")

fig_roc <- ggplot(courbes_roc, aes(x = 1 - specificity, y = sensitivity, color = modele)) +
  geom_path() +
  geom_abline(lty = 3) +
  coord_equal() +
  labs(x = "1 - spécificité", y = "Sensibilité", color = "Modèle",
       title = "Courbes ROC sur l'échantillon test") +
  theme(legend.position = "top")
sauver_figure(fig_roc, "09_courbes_roc", largeur = 6.5, hauteur = 6.5)


# ==============================================================================
# 7. INTERPRÉTATION DU MODÈLE RETENU (tâche 7)
# ==============================================================================

# Probabilité prédite de trafic élevé par catégorie (modèle Logit, recette "moyenne") :
# on fixe les variables quantitatives à leur moyenne du train et on change la catégorie.
recette_moyenne <- train %>%
  summarise(across(all_of(c(variables_nutrition, "servings")), mean))

proba_par_categorie <- tibble(category = factor(levels(train$category),
                                                levels = levels(train$category))) %>%
  bind_cols(recette_moyenne) %>%
  mutate(proba_logit = predict(modele_logit, ., type = "response")) %>%
  select(category, proba_logit) %>%
  arrange(desc(proba_logit))
print(proba_par_categorie)
sauver_tableau(proba_par_categorie, "18_proba_logit_par_categorie")

fig_proba_categorie <- ggplot(proba_par_categorie,
                              aes(x = reorder(category, proba_logit), y = proba_logit)) +
  geom_col(fill = couleurs_trafic["High"]) +
  coord_flip() +
  scale_y_continuous(labels = scales::percent, limits = c(0, 1)) +
  labs(x = "", y = "Probabilité prédite de trafic élevé",
       title = "Logit : probabilité prédite par catégorie (recette moyenne)")
sauver_figure(fig_proba_categorie, "10_proba_logit_par_categorie")

# Informations sur la session (versions de R et des packages)
sessionInfo()
