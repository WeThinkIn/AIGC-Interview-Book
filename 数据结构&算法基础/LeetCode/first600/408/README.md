# 408. 有效单词缩写

简单 · 算法 · [原题](https://leetcode.cn/problems/valid-word-abbreviation/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../407/README.md) · [下一题](../409/README.md)

验证一个由字母和长度组成的缩写能否对应给定单词。

**会员题，仅完成本地验证。** 本题参考 [Doocs 公开题型说明](https://github.com/doocs/leetcode/blob/a53b868b7e9463b2e78f72ebf819c7c40c70c68b/solution/0400-0499/0408.Valid%20Word%20Abbreviation/README.md)（CC BY-SA 4.0）核对题意和接口。方法签名依据公开资料整理，仍需与会员编辑器的当前模板核对。源码及补充测试由本书另行实现。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](solution.py) | 会员题 · 仅本地 | — | — | — | — | — |
| [C++](solution.cpp) | 会员题 · 仅本地 | — | — | — | — | — |
| [Java](Solution.java) | 会员题 · 仅本地 | — | — | — | — | — |

</div>

## 按完整数字段推进原词游标

逐字符解析缩写，连续数字作为一个整体表示跳过的长度。普通字母必须与原词当前字符相同。

### 为什么成立

每个缩写片段的消费长度都唯一，原词游标始终指向下一处还未匹配的字符。所有片段完成后必须正好走到词尾。

时间复杂度为 `O(m+n)`，辅助空间为 `O(1)`。

### 边界条件

不允许数字以零开始。累计长度超过剩余单词时可直接返回假。

### Python 3

```python
class Solution:
    def validWordAbbreviation(self, word, abbr):
        i = j = 0
        while j < len(abbr):
            if abbr[j].isdigit():
                if abbr[j] == "0":
                    return False
                size = 0
                while j < len(abbr) and abbr[j].isdigit():
                    size = size * 10 + int(abbr[j])
                    if i + size > len(word):
                        return False
                    j += 1
                i += size
            else:
                if i == len(word) or abbr[j] != word[i]:
                    return False
                i += 1
                j += 1
        return i == len(word)
```

## C++ 与 Java 的实现细节

两个游标分别指向原词和缩写。数字段不能有前导零，累计长度超过剩余原文立刻失败。字母逐个比较，结束时两边都应耗尽。时间 O(m+n)，辅助空间 O(1)。

### C++

```cpp
class Solution {
public:
    bool validWordAbbreviation(string word, string abbr) {
        int n = word.size(), m = abbr.size(), p = 0;
        for (int i = 0; i < m;) {
            char c = abbr[i];
            if (c >= '0' && c <= '9') {
                if (c == '0') return false;
                int count = 0;
                while (i < m && abbr[i] >= '0' && abbr[i] <= '9') {
                    count = count * 10 + abbr[i++] - '0';
                    if (count > n - p) return false;
                }
                p += count;
            } else {
                if (p == n || word[p++] != c) return false;
                i++;
            }
        }
        return p == n;
    }
};
```

### Java

```java
class Solution {
    public boolean validWordAbbreviation(String word, String abbr) {
        int n = word.length(), m = abbr.length(), p = 0;
        for (int i = 0; i < m;) {
            char c = abbr.charAt(i);
            if (c >= '0' && c <= '9') {
                if (c == '0') return false;
                int count = 0;
                while (i < m && abbr.charAt(i) >= '0' && abbr.charAt(i) <= '9') {
                    count = count * 10 + abbr.charAt(i++) - '0';
                    if (count > n - p) return false;
                }
                p += count;
            } else {
                if (p == n || word.charAt(p++) != c) return false;
                i++;
            }
        }
        return p == n;
    }
}
```

## 本地复核

Python 3 通过 2644 项断言、C++ 通过 0 + 15 组、Java 通过 0 + 15 组。

会员题只用自拟用例，公开样例计为零。

[复现方法](../复现.md) · [本题证据](verification.json)
