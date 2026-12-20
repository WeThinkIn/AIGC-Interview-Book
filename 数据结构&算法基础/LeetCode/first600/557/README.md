# 557. 反转字符串中的单词 III

简单 · 算法 · [原题](https://leetcode.cn/problems/reverse-words-in-a-string-iii/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../556/README.md) · [下一题](../558/README.md)

反转句子中每个单词的字符，保留词序和空格。

Python 3 推荐先看[对照解](alternative.py)。时间和内存两项均不低于另一版，至少一项更高。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [基础解](main.py) | [官网通过](https://leetcode.cn/problems/reverse-words-in-a-string-iii/submissions/764054859/) | 29/29 | 1 ms | 68.82% | 19.4 MB | 84.73% |
| [对照解](alternative.py) | [官网通过](https://leetcode.cn/problems/reverse-words-in-a-string-iii/submissions/764161427/) | 29/29 | 0 ms | 100.00% | 19.3 MB | 95.81% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 逐词翻转再按空格合并

按空格拆成各段，分别用逆向切片生成结果，再按原来的先后顺序连接。

### 为什么成立

分隔符决定了全部单词边界，翻转不改变各段长度。按原序拼接后每个空格和单词的起点仍在原位。

时间复杂度为 `O(n)`，辅助空间为 `O(n)`。

### 边界条件

使用明确的空格分隔符，单词中的标点与字母一起翻转。

### Python 3 · 基础解

```python
class Solution:
    def reverseWords(self, s):
        return " ".join(word[::-1] for word in s.split(" "))
```

## 先整体逆序，再恢复单词顺序

整体反转字符串，然后按空格切分，把单词列表顺序再反转一次并拼接。

第一次反转使每个词内部和所有词的排列同时逆序。第二次只调整词序，因此每个词内部仍是要求的逆序。

时间为 O(n)，辅助空间为 O(n)。按单个空格切分能保留连续空格对应的空项。

### Python 3 · 对照解

```python
class Solution:
    def reverseWords(self, s):
        return " ".join(s[::-1].split(" ")[::-1])
```

## C++ 与 Java 的实现细节

遇到空格或串尾就反转刚结束的半开区间，保留单词之间的原顺序。时间 O(n)，C++ 直接处理传入副本，Java 需要 O(n) 字符缓冲。

### C++

```cpp
class Solution {
public:
    string reverseWords(string s) {
        int start = 0;
        for (int i = 0; i <= s.size(); i++)
            if (i == s.size() || s[i] == ' ') {
                reverse(s.begin() + start, s.begin() + i);
                start = i + 1;
            }
        return s;
    }
};
```

### Java

```java
class Solution {
    public String reverseWords(String s) {
        char[] a = s.toCharArray();
        int start = 0;
        for (int i = 0; i <= a.length; i++)
            if (i == a.length || a[i] == ' ') {
                for (int l = start, r = i - 1; l < r; l++, r--) {
                    char t = a[l];
                    a[l] = a[r];
                    a[r] = t;
                }
                start = i + 1;
            }
        return new String(a);
    }
}
```

## 本地复核

基础解 通过 2 + 50 组、对照解 通过 2 + 50 组、C++ 通过 2 + 9 组、Java 通过 2 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
