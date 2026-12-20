# 422. 有效的单词方块

简单 · 算法 · [原题](https://leetcode.cn/problems/valid-word-square/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../421/README.md) · [下一题](../423/README.md)

判断每行的字符串是否等于同编号列自上而下读到的字符串。

**会员题，仅完成本地验证。** 本题参考 [Doocs 公开题型说明](https://github.com/doocs/leetcode/blob/a53b868b7e9463b2e78f72ebf819c7c40c70c68b/solution/0400-0499/0422.Valid%20Word%20Square/README.md)（CC BY-SA 4.0）核对题意和接口。方法签名依据公开资料整理，仍需与会员编辑器的当前模板核对。源码及补充测试由本书另行实现。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](solution.py) | 会员题 · 仅本地 | — | — | — | — | — |
| [C++](solution.cpp) | 会员题 · 仅本地 | — | — | — | — | — |
| [Java](Solution.java) | 会员题 · 仅本地 | — | — | — | — | — |

</div>

## 逐字符检查转置位置

对第 i 行第 j 个字符，先确认第 j 行存在且长于 i，再比较两个对称位置。

### 为什么成立

任意多出的格子都会在扫描自身时发现缺失的对称位置。所有格子配对且相等，行列便完全相同。

时间复杂度为 `O(S)，S 为总字符数`，辅助空间为 `O(1)`。

### 边界条件

行长可以不同，不能只扫主对角线上方，也不能直接用截短到最短行的转置。

### Python 3

```python
class Solution:
    def validWordSquare(self, words):
        n = len(words)
        for i, row in enumerate(words):
            for j, c in enumerate(row):
                if j >= n or len(words[j]) <= i or words[j][i] != c:
                    return False
        return True
```

## C++ 与 Java 的实现细节

逐个已有字符检查转置后的位置是否存在且相同。行长允许不同，所以必须先验证另一行及其长度。时间 O(行数+总字符数)，辅助空间 O(1)。

### C++

```cpp
class Solution {
public:
    bool validWordSquare(vector<string>& words) {
        for (int i = 0; i < words.size(); i++)
            for (int j = 0; j < words[i].size(); j++)
                if (j >= words.size() || i >= words[j].size() || words[i][j] != words[j][i])
                    return false;
        return true;
    }
};
```

### Java

```java
class Solution {
    public boolean validWordSquare(List<String> words) {
        for (int i = 0; i < words.size(); i++)
            for (int j = 0; j < words.get(i).length(); j++)
                if (j >= words.size() || i >= words.get(j).length()
                    || words.get(i).charAt(j) != words.get(j).charAt(i))
                    return false;
        return true;
    }
}
```

## 本地复核

Python 3 通过 5 项断言、C++ 通过 0 + 5 组、Java 通过 0 + 5 组。

会员题只用自拟用例，公开样例计为零。

[复现方法](../复现.md) · [本题证据](verification.json)
