class FileSystem {
    struct Entry {
        map<string, Entry> children;
        string content;
        bool file = false;
    };
    Entry root;
    Entry& walk(const string& path) {
        Entry* p = &root;
        istringstream in(path);
        string name;
        while (getline(in, name, '/'))
            if (!name.empty()) p = &p->children[name];
        return *p;
    }

public:
    vector<string> ls(string path) {
        auto& p = walk(path);
        if (p.file) return {path.substr(path.rfind('/') + 1)};
        vector<string> out;
        for (auto& [name, v] : p.children)
            out.push_back(name);
        return out;
    }
    void mkdir(string path) {
        walk(path);
    }
    void addContentToFile(string filePath, string content) {
        auto& p = walk(filePath);
        p.file = true;
        p.content += content;
    }
    string readContentFromFile(string filePath) {
        return walk(filePath).content;
    }
};
