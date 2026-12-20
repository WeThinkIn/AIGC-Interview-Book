# 481. 神奇字符串

中等 · 算法 · [原题](https://leetcode.cn/problems/magical-string/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../480/README.md) · [下一题](../482/README.md)

一个只含一和二的序列，其连续段长度依次等于序列自身，求前 n 项中一的数量。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/magical-string/submissions/764051774/) | 64/64 | 29 ms | 100.00% | 19.2 MB | 84.18% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 双指针逐段生成自描述序列

固定最初三个数字 1、2、2。从第三个数字开始读下一段长度，在尾部追加交替的数字一或二。

### 为什么成立

已有前缀给出了下一段的长度，连续段的值在一和二之间交替，因此后续内容唯一确定。每次读一个长度至少追加一项，读指针不会越界。

时间复杂度为 `O(n)`，辅助空间为 `O(n)`。

### 边界条件

最后一次可能多追加一项，统计时只考虑前 n 项。

### Python 3

```python
class Solution:
    def magicalString(self, n):
        if n <= 3:
            return 1
        seq = bytearray([1, 2, 2])
        i = 2
        value = 1
        while len(seq) < n:
            seq.append(value)
            if seq[i] == 2:
                seq.append(value)
            value = 3 - value
            i += 1
        return seq.count(1, 0, n)
```

## C++ 与 Java 的实现细节

初始序列 122 同时确定前两个连续段。读指针从第三个数字开始取段长，写指针交替追加 1 或 2，最后一段只写到指定长度。时间和空间 O(n)。

### C++

```cpp
class Solution {
public:
    int magicalString(int n) {
        if (n <= 3) return n == 0 ? 0 : 1;
        vector<char> a(n + 1);
        a[0] = 1;
        a[1] = a[2] = 2;
        int x = 1, i = 2, end = 3, ans = 1;
        while (end < n) {
            int len = a[i++];
            for (int t = 0; t < len && end < n; t++) {
                a[end++] = (char)x;
                if (x == 1) ans++;
            }
            x = 3 - x;
        }
        return ans;
    }
};
```

### Java

```java
class Solution {
    public int magicalString(int n) {
        if (n <= 3) return n == 0 ? 0 : 1;
        char[] a = new char[n + 1];
        a[0] = 1;
        a[1] = a[2] = 2;
        int x = 1, i = 2, end = 3, ans = 1;
        while (end < n) {
            int len = a[i++];
            for (int t = 0; t < len && end < n; t++) {
                a[end++] = (char) x;
                if (x == 1) ans++;
            }
            x = 3 - x;
        }
        return ans;
    }
}
```

## 本地复核

Python 3 通过 2 + 65 组、C++ 通过 2 + 9 组、Java 通过 2 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
