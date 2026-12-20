# 186. 反转字符串中的单词 II

中等 · 算法 · [原题](https://leetcode.cn/problems/reverse-words-in-a-string-ii/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../185/README.md) · [下一题](../187/README.md)

就地反转字符数组中的单词顺序，同时保持单词内部字母顺序。

**会员题，仅完成本地验证。** 本题参考 [Doocs 公开题型说明](https://github.com/doocs/leetcode/blob/a53b868b7e9463b2e78f72ebf819c7c40c70c68b/solution/0100-0199/0186.Reverse%20Words%20in%20a%20String%20II/README.md)（CC BY-SA 4.0）核对题意和接口。方法签名依据公开资料整理，仍需与会员编辑器的当前模板核对。源码及补充测试由本书另行实现。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](solution.py) | 会员题 · 仅本地 | — | — | — | — | — |
| [C++](solution.cpp) | 会员题 · 仅本地 | — | — | — | — | — |
| [Java](Solution.java) | 会员题 · 仅本地 | — | — | — | — | — |

</div>

## 整体反转后原地恢复每个单词

先交换对称位置反转整个数组，再按空格定位单词，将每一段内部反转回来。

### 为什么成立

整体反转同时颠倒词序和词内次序，第二轮只抵消词内的反转，因此留下所需词序。

时间复杂度为 `O(n)`，辅助空间为 `O(1)`。

### 边界条件

最后一个单词后没有空格，用数组末端作为额外的结束位置。

### Python 3

```python
class Solution:
    def reverseWords(self, s):
        def flip(a, b):
            while a < b:
                s[a], s[b] = s[b], s[a]
                a += 1
                b -= 1

        flip(0, len(s) - 1)
        start = 0
        for i in range(len(s) + 1):
            if i == len(s) or s[i] == " ":
                flip(start, i - 1)
                start = i + 1
```

## C++ 与 Java 的实现细节

先翻转整个字符数组，单词顺序已变成目标顺序，再单独翻转每个单词恢复其内部拼写。直接修改字符数组，时间 O(n)，空间 O(1)。

### C++

```cpp
class Solution {
public:
    void reverseWords(vector<char>& s) {
        reverse(s.begin(), s.end());
        int l = 0;
        for (int r = 0; r <= s.size(); r++)
            if (r == s.size() || s[r] == ' ') {
                reverse(s.begin() + l, s.begin() + r);
                l = r + 1;
            }
    }
};
```

### Java

```java
class Solution {
    private void reverse(char[] a, int l, int r) {
        while (l < r) {
            char c = a[l];
            a[l++] = a[r];
            a[r--] = c;
        }
    }
    public void reverseWords(char[] s) {
        reverse(s, 0, s.length - 1);
        int l = 0;
        for (int r = 0; r <= s.length; r++)
            if (r == s.length || s[r] == ' ') {
                reverse(s, l, r - 1);
                l = r + 1;
            }
    }
}
```

## 本地复核

Python 3 通过 8 项断言、C++ 通过 0 + 4 组、Java 通过 0 + 4 组。

会员题只用自拟用例，公开样例计为零。

[复现方法](../复现.md) · [本题证据](verification.json)
