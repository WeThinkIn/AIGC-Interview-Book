class RandomizedCollection {
    vector<pair<int, int>> values;
    unordered_map<int, vector<int>> ids;
    mt19937 rng{random_device{}()};

public:
    bool insert(int val) {
        auto& group = ids[val];
        values.emplace_back(val, group.size());
        group.push_back(values.size() - 1);
        return group.size() == 1;
    }
    bool remove(int val) {
        auto p = ids.find(val);
        if (p == ids.end()) return false;
        auto& group = p->second;
        int k = group.back();
        group.pop_back();
        if (k + 1 != values.size()) {
            auto [v, i] = values.back();
            values[k] = values.back();
            ids[v][i] = k;
        }
        values.pop_back();
        if (group.empty()) ids.erase(p);
        return true;
    }
    int getRandom() {
        return values[uniform_int_distribution<int>(0, values.size() - 1)(rng)].first;
    }
};
