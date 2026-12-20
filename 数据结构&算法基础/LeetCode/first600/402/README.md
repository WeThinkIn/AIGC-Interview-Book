# 402. 移掉 K 位数字

中等 · 算法 · [原题](https://leetcode.cn/problems/remove-k-digits/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../401/README.md) · [下一题](../403/README.md)

从十进制字符串中恰好删掉 k 位，使剩余整数尽量小。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/remove-k-digits/submissions/764047874/) | 44/44 | 18 ms | 82.93% | 20.4 MB | 30.94% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 用删除预算换取更小的高位

扫描每个数字时，若它比栈顶小且还能删除，就连续弹栈。扫描结束仍有额度，统一从尾部删除，再清理前导零。

### 为什么成立

等长结果由最早不同的数字决定。在首个下降处，删除较大的前一位能让较小数字提前，优于将机会留到更低位。若所有数字非降，删尾最有利。

时间复杂度为 `O(n)`，辅助空间为 `O(n)`。

### 边界条件

删除额度为零时不能使用负零作为切片起点。全部删除或只剩零时返回单个零。

### Python 3

```python
class Solution:
    def removeKdigits(self, num, k):
        stack = []
        for c in num:
            while k and stack and stack[-1] > c:
                stack.pop()
                k -= 1
            stack.append(c)
        if k:
            del stack[-k:]
        return "".join(stack).lstrip("0") or "0"
```

## C++ 与 Java 的实现细节

新数字比栈顶小时，优先删去高位较大的栈顶，剩余删除次数再从末尾扣除。最后跳过前导零，空结果补零。时间 O(n)，C++ 复用输入副本，Java 使用 O(n) 字符数组。

### C++

```cpp
class Solution {
public:
    string removeKdigits(string num, int k) {
        int len = 0;
        for (char c : num) {
            while (k && len && num[len - 1] > c) {
                --k;
                --len;
            }
            num[len++] = c;
        }
        len -= k;
        int start = 0;
        while (start < len && num[start] == '0')
            ++start;
        return start == len ? "0" : num.substr(start, len - start);
    }
};
```

### Java

```java
class Solution {
    public String removeKdigits(String num, int k) {
        char[] a = num.toCharArray();
        int len = 0;
        for (char c : a) {
            while (k > 0 && len > 0 && a[len - 1] > c) {
                --k;
                --len;
            }
            a[len++] = c;
        }
        len -= k;
        int start = 0;
        while (start < len && a[start] == '0')
            ++start;
        return start == len ? "0" : new String(a, start, len - start);
    }
}
```

## 本地复核

Python 3 通过 3 + 65 组、C++ 通过 3 + 9 组、Java 通过 3 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
