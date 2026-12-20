# 500. 键盘行

简单 · 算法 · [原题](https://leetcode.cn/problems/keyboard-row/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../499/README.md) · [下一题](../501/README.md)

筛出只使用英文键盘同一行字母就能输入的单词。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/keyboard-row/submissions/764052562/) | 28/28 | 0 ms | 100.00% | 18.9 MB | 98.10% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 将字母映射为键盘行号

先建立小写字母到行号的固定映射。每个词转成小写后收集行号，若只有一个不同值就保留原词。

### 为什么成立

所有字符都来自同一行，等价于其行号集合恰有一个元素，逐词筛选即可。

时间复杂度为 `O(S)，S 为所有单词字符总数`，辅助空间为 `O(L)，L 为最长单词长度`。

### 边界条件

大小写只在判定时统一。返回时保留原单词的大小写与出现顺序。

### Python 3

```python
class Solution:
    def findWords(self, words):
        row = {
            c: i
            for i, line in enumerate(("qwertyuiop", "asdfghjkl", "zxcvbnm"))
            for c in line
        }
        return [w for w in words if len({row[c] for c in w.lower()}) == 1]
```

## C++ 与 Java 的实现细节

把每个英文字母映射到键盘行号，忽略大小写。只要出现与首字母不同行的字符就跳过当前单词。扫描代价与总字符数成正比，辅助表长度固定。

### C++

```cpp
class Solution {
public:
    vector<string> findWords(vector<string>& words) {
        const string row = "12210111011122000010020202";
        vector<string> ans;
        for (auto& w : words) {
            char r = row[tolower(w[0]) - 'a'];
            bool ok = true;
            for (char c : w)
                if (row[tolower(c) - 'a'] != r) {
                    ok = false;
                    break;
                }
            if (ok) ans.push_back(w);
        }
        return ans;
    }
};
```

### Java

```java
class Solution {
    public String[] findWords(String[] words) {
        String row = "12210111011122000010020202";
        List<String> ans = new ArrayList<>();
        for (String word : words) {
            char r = row.charAt(Character.toLowerCase(word.charAt(0)) - 'a');
            boolean ok = true;
            for (int i = 1; i < word.length(); i++)
                if (row.charAt(Character.toLowerCase(word.charAt(i)) - 'a') != r) {
                    ok = false;
                    break;
                }
            if (ok) ans.add(word);
        }
        return ans.toArray(new String[0]);
    }
}
```

## 本地复核

Python 3 通过 3 + 65 组、C++ 通过 3 + 9 组、Java 通过 3 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
