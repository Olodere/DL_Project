from selenium import webdriver
from selenium.webdriver.common.by import By

#General convention for news articles is to have the headlines be h1 elements
#This gets the first h1 element assumning its the headline (doesn't work if its not a news article)
def get_headline(driver):
    try:
        header = driver.find_element(By.TAG_NAME, "h1").text
        return header
    except:
        return ""

#Gets the text on a website
def get_text(driver):
    #If the website has an element "article" (usually associated with news articles), it gets the text in that article
    #This helps narrow down the information on a site so it doesn't collect all of the information on a website if it doesnt have to
    try:
        text = ""
        element = driver.find_element(By.TAG_NAME, "article")
        for paragraph in element.find_elements(By.TAG_NAME, "p"):
            text += paragraph.text
        return text
    
    #---Might remove this---#
    #If the website doesnt, have an article element, it just retrieves the text from any paragraph element on the site
        #This is usually much more noisy and could collect information from sites that don't have any news on them
    except:
        try:
            text = ""
            for paragraph in driver.find_elements(By.TAG_NAME, "p"):
                text += paragraph.text
            return text
        #Websites that don't have any paragraphs on them will return an empty string
        except:
            return ""

#Gets all links in the site the driver is currently on
def get_links(driver):
    links = []
    for element in driver.find_elements(By.TAG_NAME, 'a'):
        attribute = element.get_attribute("href")
        
        #Some filtering since Duckduck Go has a built in ai and every header link has 'duckduckgo' in it
        #Helps not visit any unnecesary sites later on
        if (attribute is not None
            and 'duckduckgo' not in attribute
            and 'duck.ai' not in attribute
            and attribute not in links):

            links.append(element.get_attribute('href'))
    return links

#Wrapper for the get_headline and get_text functions
def get_text_from_url(driver, url):
    driver.get(url)
    return {"link": url , "headline":get_headline(driver) , "text": get_text(driver)}

#Stores text and links gathered in their corresponding output file
#used for testing
def store_text(text, *links):
    testOutFile = "test_output.txt"
    linkOutFile = "link_output.txt"

    with open(testOutFile, "a", encoding="utf-8") as f:
        for line in text:
            f.write(line)
            f.write("\n")
    if links:
        with open(linkOutFile, "a", encoding="utf-8") as f:
            for line in links:
                if line is not None:
                    f.write(line)
                    f.write("\n")

#Used for finding articles posted on certain days for a given ticker symbol
def format_url(search_term, date):
    terms = search_term.strip()
    print(terms)
    link = "https://www.duckduckgo.com/?q="
    if(type(terms) == str):
        link+=terms
    else:
        for term in terms:
            link += term + "+"
    link += "&df=" + date + ".." + date + "&t=h_"
    print(link)
    return link

def spraper(ticker_symbol, date):
    options = webdriver.FirefoxOptions()
    options.add_argument("--no-sandbox")
    options.add_argument("--headless")
    options.add_argument("--window-size=1920,1080")
    driver = webdriver.Firefox(options=options)
    
    noisy_data = []
    driver.get(format_url(ticker_symbol,date))
    links = get_links(driver)

    for link in links:
        print(link)
        try:
            noisy_data.append(get_text_from_url(driver, link))
        except:
            continue
            
    driver.quit()
    for site in noisy_data:
        print("-"*100)
        print(f"link: {site["link"]} \nHeadline: {site["headline"]} \nText Length: {len(site["text"])}")