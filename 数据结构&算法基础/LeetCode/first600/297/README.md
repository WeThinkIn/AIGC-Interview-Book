# 297. 二叉树的序列化与反序列化

困难 · 算法 · [原题](https://leetcode.cn/problems/serialize-and-deserialize-binary-tree/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../296/README.md) · [下一题](../298/README.md)

设计二叉树的编码与解码操作，要求往返后保留全部节点值和树形。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/serialize-and-deserialize-binary-tree/submissions/764040450/) | 53/53 | 92 ms | 78.21% | 22 MB | 86.84% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 层序编码保留中间空位，省略尾部空位

按层序写出节点值和代表空指针的井号。末尾连续空指针可以省略。解码时对队列中的每个非空节点依次读取左右孩子，数据耗尽就补空指针。

### 为什么成立

每个非空节点在编码和解码时都占用相同的两个孩子位置，队列中的节点次序也一致。由根向下可以唯一恢复整棵树。

时间复杂度为 `O(n)`，辅助空间为 `O(n)`。

### 边界条件

只有尾部空标记可删除。删除中间的空位会混淆左孩子和右孩子。空树编码为空串。

### Python 3

```python
from collections import deque


class Codec:
    def serialize(self, root):
        values = []
        queue = deque([root])
        while queue:
            node = queue.popleft()
            if node is None:
                values.append("#")
            else:
                values.append(str(node.val))
                queue.extend((node.left, node.right))
        while values and values[-1] == "#":
            values.pop()
        return ",".join(values)

    def deserialize(self, data):
        if not data:
            return None
        values = iter(data.split(","))
        root = TreeNode(int(next(values)))
        queue = deque([root])
        while queue:
            node = queue.popleft()
            for side in ("left", "right"):
                value = next(values, "#")
                if value != "#":
                    child = TreeNode(int(value))
                    setattr(node, side, child)
                    queue.append(child)
        return root
```

## C++ 与 Java 的实现细节

采用带空节点标记的层序编码。解码时每次只为出队的非空节点读取一对孩子，保留缺失孩子的方向。迭代队列避免深链递归溢出。按节点值长度有界计，时间与空间均为 O(n)。

### C++

```cpp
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
```

### Java

```java
public class Codec {
    public String serialize(TreeNode root) {
        if (root == null) return "";
        StringBuilder s = new StringBuilder();
        s.append(root.val);
        Deque<TreeNode> q = new ArrayDeque<>();
        q.add(root);
        while (!q.isEmpty()) {
            TreeNode p = q.remove();
            if (p.left == null)
                s.append(" #");
            else {
                s.append(' ').append(p.left.val);
                q.add(p.left);
            }
            if (p.right == null)
                s.append(" #");
            else {
                s.append(' ').append(p.right.val);
                q.add(p.right);
            }
        }
        return s.toString();
    }
    public TreeNode deserialize(String data) {
        if (data.isEmpty()) return null;
        StringTokenizer in = new StringTokenizer(data);
        TreeNode root = new TreeNode(Integer.parseInt(in.nextToken()));
        Deque<TreeNode> q = new ArrayDeque<>();
        q.add(root);
        while (!q.isEmpty()) {
            TreeNode p = q.remove();
            String a = in.nextToken(), b = in.nextToken();
            if (!a.equals("#")) q.add(p.left = new TreeNode(Integer.parseInt(a)));
            if (!b.equals("#")) q.add(p.right = new TreeNode(Integer.parseInt(b)));
        }
        return root;
    }
}
```

## 本地复核

Python 3 通过 2 + 90 组、C++ 通过 2 + 9 组、Java 通过 2 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
