class Codec {
public:
    string serialize(TreeNode* root) {
        if (!root) return "";
        string s = to_string(root->val);
        queue<TreeNode*> q;
        q.push(root);
        while (!q.empty()) {
            auto p = q.front();
            q.pop();
            for (auto c : {p->left, p->right}) {
                s += ' ';
                if (c) {
                    s += to_string(c->val);
                    q.push(c);
                } else
                    s += '#';
            }
        }
        return s;
    }
    TreeNode* deserialize(string data) {
        if (data.empty()) return nullptr;
        istringstream in(data);
        string v;
        in >> v;
        TreeNode* root = new TreeNode(stoi(v));
        queue<TreeNode*> q;
        q.push(root);
        while (!q.empty()) {
            auto p = q.front();
            q.pop();
            for (auto field : {&p->left, &p->right}) {
                in >> v;
                if (v != "#") {
                    *field = new TreeNode(stoi(v));
                    q.push(*field);
                }
            }
        }
        return root;
    }
};
