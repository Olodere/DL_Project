from selenium import webdriver
from selenium.webdriver.common.by import By

def get_headline(driver):
    try:
        header = driver.find_element(By.TAG_NAME, "h1").text
        return header
    except:
        return ""

def get_text(driver):
    try:
        text = ""
        element = driver.find_element(By.TAG_NAME, "article")
        for paragraph in element.find_elements(By.TAG_NAME, "p"):
            text += paragraph.text
        return text
    except:
        try:
            text = ""
            for paragraph in driver.find_elements(By.TAG_NAME, "p"):
                text += paragraph.text
            return text
        except:
            return ""

def get_links(driver):
    links = []
    for element in driver.find_elements(By.TAG_NAME, 'a'):
        attribute = element.get_attribute("href")
        if (attribute is not None
            and 'duckduckgo' not in attribute
            and 'duck.ai' not in attribute
            and attribute not in links):

            links.append(element.get_attribute('href'))
    return links

def get_text_from_url(driver, url):
    driver.get(url)
    return {"link": url , "headline":get_headline(driver) , "text": get_text(driver)}

    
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

def main():
    options = webdriver.FirefoxOptions()
    options.add_argument("--no-sandbox")
    options.add_argument("--headless")
    options.add_argument("--window-size=1920,1080")
    driver = webdriver.Firefox(options=options)
    
    noisy_data = []
    driver.get(format_url("nvidia","2025-09-11"))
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
main()