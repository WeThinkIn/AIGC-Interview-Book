class BSTIterator {
    vector<TreeNode*> path;
    void descend(TreeNode* p) {
        while (p) {
            path.push_back(p);
            p = p->left;
        }
    }

public:
    BSTIterator(TreeNode* root) { descend(root); }
    int next() {
        auto p = path.back();
        path.pop_back();
        descend(p->right);
        return p->val;
    }
    bool hasNext() { return !path.empty(); }
};
