# 429. N 叉树的层序遍历

中等 · 算法 · [原题](https://leetcode.cn/problems/n-ary-tree-level-order-traversal/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../428/README.md) · [下一题](../430/README.md)

按照从上到下、同层从左到右的顺序输出 N 叉树，每层一组。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/n-ary-tree-level-order-traversal/submissions/764049081/) | 38/38 | 57 ms | 82.57% | 20.6 MB | 94.53% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 按父节点出现顺序展开下一层

当前层用数组保存。先收集这一层的值，再按当前节点的顺序把各自的孩子拼成下一层。

### 为什么成立

父节点按层内顺序排列，每组孩子也有固定的先后顺序。按这个顺序拼接，自然保持下一层的从左到右次序。w 是最大层宽。

时间复杂度为 `O(n)`，辅助空间为 `O(w)`。

### 边界条件

空根应返回空数组。机器输入中的空值用于分隔孩子组，传给方法时已经转换成节点。

### Python 3

```python
class Solution:
    def levelOrder(self, root):
        if not root:
            return []
        layer = [root]
        answer = []
        while layer:
            answer.append([node.val for node in layer])
            layer = [child for node in layer for child in node.children]
        return answer
```

## C++ 与 Java 的实现细节

每轮先固定当前层的节点数。出队时按题面顺序追加所有孩子，新节点留给下一轮。时间 O(n)，不计结果，队列空间 O(最大层宽)。

### C++

```cpp
class Solution {
public:
    vector<vector<int>> levelOrder(Node* root) {
        vector<vector<int>> ans;
        if (!root) return ans;
        queue<Node*> q;
        q.push(root);
        while (!q.empty()) {
            int size = q.size();
            auto& row = ans.emplace_back();
            row.reserve(size);
            while (size--) {
                auto p = q.front();
                q.pop();
                row.push_back(p->val);
                for (auto c : p->children)
                    q.push(c);
            }
        }
        return ans;
    }
};
```

### Java

```java
class Solution {
    public List<List<Integer>> levelOrder(Node root) {
        List<List<Integer>> out = new ArrayList<>();
        if (root == null) return out;
        Deque<Node> q = new ArrayDeque<>();
        q.add(root);
        while (!q.isEmpty()) {
            int n = q.size();
            List<Integer> row = new ArrayList<>(n);
            while (n-- > 0) {
                Node p = q.remove();
                row.add(p.val);
                if (p.children != null) q.addAll(p.children);
            }
            out.add(row);
        }
        return out;
    }
}
```

## 本地复核

Python 3 通过 2 + 47 组、C++ 通过 2 + 9 组、Java 通过 2 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
