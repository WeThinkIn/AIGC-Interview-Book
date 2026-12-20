class ZigzagIterator {
    using It = vector<int>::const_iterator;
    queue<pair<It, It>> q;

public:
    ZigzagIterator(vector<int>& v1, vector<int>& v2) {
        if (!v1.empty()) q.emplace(v1.begin(), v1.end());
        if (!v2.empty()) q.emplace(v2.begin(), v2.end());
    }
    int next() {
        auto p = q.front();
        q.pop();
        int x = *p.first++;
        if (p.first != p.second) q.push(p);
        return x;
    }
    bool hasNext() {
        return !q.empty();
    }
};
