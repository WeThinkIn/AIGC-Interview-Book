class Twitter {
    using Post = pair<int, int>;
    unordered_map<int, deque<Post>> posts;
    unordered_map<int, unordered_set<int>> follows;
    int tick = 0;

public:
    void postTweet(int userId, int tweetId) {
        auto& q = posts[userId];
        q.emplace_front(++tick, tweetId);
        if (q.size() > 10) q.pop_back();
    }
    vector<int> getNewsFeed(int userId) {
        priority_queue<Post, vector<Post>, greater<Post>> top;
        auto take = [&](int u) {
            auto it = posts.find(u);
            if (it == posts.end()) return;
            for (auto& x : it->second) {
                if (top.size() == 10) {
                    if (x.first < top.top().first) break;
                    top.pop();
                }
                top.push(x);
            }
        };
        take(userId);
        for (int u : follows[userId])
            take(u);
        vector<int> ans(top.size());
        while (!top.empty()) {
            ans[top.size() - 1] = top.top().second;
            top.pop();
        }
        return ans;
    }
    void follow(int a, int b) {
        if (a != b) follows[a].insert(b);
    }
    void unfollow(int a, int b) {
        follows[a].erase(b);
    }
};
