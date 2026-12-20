# 331. 验证二叉树的前序序列化

中等 · 算法 · [原题](https://leetcode.cn/problems/verify-preorder-serialization-of-a-binary-tree/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../330/README.md) · [下一题](../332/README.md)

判断逗号分隔的先序序列能否表示一棵完整二叉树，空节点以井号表示。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/verify-preorder-serialization-of-a-binary-tree/submissions/764044870/) | 152/152 | 0 ms | 100.00% | 19 MB | 82.94% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 统计还需填入的子节点位置

开始时有一个根位置。每个标记占用一个位置，非空节点再提供两个孩子位置，空节点不提供新位置。

### 为什么成立

从先序顺序依次填入最靠前的空位时，只要还有位置就能继续。中途无位置或结束时仍有位置都说明无法恰好构成一棵树。

时间复杂度为 `O(n)，n 为字符串长度`，辅助空间为 `O(n)，用于分词`。

### 边界条件

单个井号代表合法空树。实际节点没有孩子时仍需两个空标记。

### Python 3

```python
class Solution:
    def isValidSerialization(self, preorder):
        slots = 1
        for value in preorder.split(","):
            if slots == 0:
                return False
            slots += -1 if value == "#" else 1
        return slots == 0
```

## C++ 与 Java 的实现细节

根节点占一个初始槽。每个词消耗一槽，非空节点再产生两槽。在读词之前槽数必须为正，读完后必须恰好归零。只扫描逗号分隔位置，时间 O(n)，空间 O(1)。

### C++

```cpp
class Solution {
public:
    bool isValidSerialization(string preorder) {
        int slots = 1;
        for (int i = 0; i < preorder.size(); i++) {
            if (i > 0 && preorder[i - 1] != ',') continue;
            if (slots == 0) return false;
            slots += preorder[i] == '#' ? -1 : 1;
        }
        return slots == 0;
    }
};
```

### Java

```java
class Solution {
    public boolean isValidSerialization(String preorder) {
        int slots = 1;
        for (int i = 0; i < preorder.length(); i++) {
            if (i > 0 && preorder.charAt(i - 1) != ',') continue;
            if (slots == 0) return false;
            slots += preorder.charAt(i) == '#' ? -1 : 1;
        }
        return slots == 0;
    }
}
```

## 本地复核

Python 3 通过 3 + 75 组、C++ 通过 3 + 9 组、Java 通过 3 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
