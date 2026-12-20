# 345. 反转字符串中的元音字母

简单 · 算法 · [原题](https://leetcode.cn/problems/reverse-vowels-of-a-string/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../344/README.md) · [下一题](../346/README.md)

反转字符串中所有元音的次序，其余字符位置保持不变。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/reverse-vowels-of-a-string/submissions/764045462/) | 481/481 | 7 ms | 91.30% | 20.2 MB | 75.09% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 从两侧寻找尚未交换的元音

左右游标向内移动，遇到非元音就跳过。两端都是元音时互换并同时收缩。

### 为什么成立

每次配对的都是剩余元音序列的首尾字符，交换后它们的位置已经固定。递推到空区间或单个字符就得到完整反转。

时间复杂度为 `O(n)`，辅助空间为 `O(n)，用于可修改的字符列表`。

### 边界条件

大小写元音都要参与，并原样保留各字符的大小写。

### Python 3

```python
class Solution:
    def reverseVowels(self, s):
        a = list(s)
        vowels = set("aeiouAEIOU")
        i, j = 0, len(a) - 1
        while i < j:
            if a[i] not in vowels:
                i += 1
            elif a[j] not in vowels:
                j -= 1
            else:
                a[i], a[j] = a[j], a[i]
                i += 1
                j -= 1
        return "".join(a)
```

## C++ 与 Java 的实现细节

两端分别跳过非元音，找到一对后交换。大小写元音同时识别。时间 O(n)，C++ 在传入副本上操作，Java 需要 O(n) 字符缓冲区。

### C++

```cpp
class Solution {
public:
    string reverseVowels(string s) {
        auto vowel = [](char c) {
            switch (c | 32) {
                case 'a':
                case 'e':
                case 'i':
                case 'o':
                case 'u':
                    return true;
                default:
                    return false;
            }
        };
        int i = 0, j = (int)s.size() - 1;
        while (i < j) {
            if (!vowel(s[i]))
                i++;
            else if (!vowel(s[j]))
                j--;
            else
                swap(s[i++], s[j--]);
        }
        return s;
    }
};
```

### Java

```java
class Solution {
    public String reverseVowels(String s) {
        char[] a = s.toCharArray();
        int i = 0, j = a.length - 1;
        while (i < j) {
            if ("aeiouAEIOU".indexOf(a[i]) < 0)
                i++;
            else if ("aeiouAEIOU".indexOf(a[j]) < 0)
                j--;
            else {
                char t = a[i];
                a[i++] = a[j];
                a[j--] = t;
            }
        }
        return new String(a);
    }
}
```

## 本地复核

Python 3 通过 2 + 75 组、C++ 通过 2 + 9 组、Java 通过 2 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
