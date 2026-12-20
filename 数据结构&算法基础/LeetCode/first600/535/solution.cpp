class Solution {
    vector<string> urls;

public:
    string encode(string longUrl) {
        urls.push_back(move(longUrl));
        return "https://tinyurl.com/" + to_string(urls.size() - 1);
    }
    string decode(string shortUrl) {
        return urls.at(stoull(shortUrl.substr(shortUrl.rfind('/') + 1)));
    }
};
