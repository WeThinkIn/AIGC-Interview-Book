public class Codec {
    private final List<String> urls = new ArrayList<>();
    public String encode(String longUrl) {
        urls.add(longUrl);
        return "https://tinyurl.com/" + (urls.size() - 1);
    }
    public String decode(String shortUrl) {
        return urls.get(Integer.parseInt(shortUrl.substring(shortUrl.lastIndexOf('/') + 1)));
    }
}
