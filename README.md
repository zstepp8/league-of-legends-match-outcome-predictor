# league-of-legends-match-outcome-predictor
Predicts the outcome of champion select based on the champions that are picked by each team.

The scraper class collects the match data from 3000 matches (10 most recent matches from all 300 challenger players). It also formats the data and writes it to a file, which can then be fed into the Predictor class to train the model and predict the outcomes of any soloqueue game.

Usage:

If you want to scrape the dataset yourself (You can also just download the 3 json files included in this directory to use my scraped dataset and skip this step):
- Inside the scraper class, set the RiotAPIKey variable to your riot api key.
- Create a scraper object and call getChallengerPlayers()
- Grab all the puuids from the returned json file.
- Get a list of all 3000 match IDs by feeding the puuids list into getAllGamesInListOfPuuids() (If you've done this once, you can swap to getMatchListByPuuidFromFile() to run through it much quicker).
- Call writeChampsAndVictorsToFile() to write the match data for all 3000 matches to a json file. This will take a long time, as the Riot API rate limits api calls. It took about an hour on my pc.

Once you have your dataset:
- Create a predictor object
- Create a one-hot encoding matrix by calling the function createOneHotEncodingMatrix(). We'll feed this matrix into the model.
- Train the model using the matrix by calling trainMLOnHotEncodingMatrix()

Now the model is trained! You can predict matches by creating 2 arrays of 5 strings each containing the champion names, and feeding them along with the model into predict()

You can also get a pandas dataframe back from seeOpChampions() once the model is trained to get the "weights" of all champions in the game. I've included some code to sort and loop through this dataframe in main(). It finds the champion's rank in the impact ladder, and displays it along with the champion's average percentage impact on the game.
