# 541. 反转字符串 II

简单 · 算法 · [原题](https://leetcode.cn/problems/reverse-string-ii/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../540/README.md) · [下一题](../542/README.md)

每隔 2k 个字符翻转这一块的前 k 个字符。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/reverse-string-ii/submissions/764054358/) | 60/60 | 0 ms | 100.00% | 18.9 MB | 96.24% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 按两倍步长分块拼接

每块先追加逆序的前半段，再追加未改动的后半段。切片越过末尾时自动截断。

### 为什么成立

步长正好等于块长，每个字符只属于一块。对最后不足 k 的一块，前半切片覆盖全部剩余字符而后半切片为空。

时间复杂度为 `O(n)`，辅助空间为 `O(n)`。

### 边界条件

k 大于整串长度时需要反转整个字符串。

### Python 3

```python
class Solution:
    def reverseStr(self, s, k):
        pieces = []
        for i in range(0, len(s), 2 * k):
            pieces.append(s[i : i + k][::-1])
            pieces.append(s[i + k : i + 2 * k])
        return "".join(pieces)
```

## C++ 与 Java 的实现细节

每隔 2k 个字符处理一次，翻转终点取第 k 个字符和末尾中更早的位置。时间 O(n)，C++ 复用输入副本，Java 需要 O(n) 字符缓冲。

### C++

```cpp
class Solution {
public:
    string reverseStr(string s, int k) {
        for (int i = 0; i < s.size(); i += 2 * k)
            reverse(s.begin() + i, s.begin() + min((int)s.size(), i + k));
        return s;
    }
};
```

### Java

```java
class Solution {
    public String reverseStr(String s, int k) {
        char[] a = s.toCharArray();
        for (int start = 0; start < a.length; start += 2 * k)
            for (int l = start, r = Math.min(a.length, start + k) - 1; l < r; l++, r--) {
                char t = a[l];
                a[l] = a[r];
                a[r] = t;
            }
        return new String(a);
    }
}
```

## 本地复核

Python 3 通过 2 + 50 组、C++ 通过 2 + 9 组、Java 通过 2 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
