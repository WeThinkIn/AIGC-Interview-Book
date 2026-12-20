# 357. 统计各位数字都不同的数字个数

中等 · 算法 · [原题](https://leetcode.cn/problems/count-numbers-with-unique-digits/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../356/README.md) · [下一题](../358/README.md)

统计从零到十的 n 次幂之前，十进制中各位互不相同的整数数量。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/count-numbers-with-unique-digits/submissions/764045805/) | 9/9 | 0 ms | 100.00% | 19.2 MB | 19.49% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 按十进制有效位数计数

零和九个一位正整数合计十种。多位正整数首位有九种选择，之后每加一位就从尚未用过的数字里任选一个。

### 为什么成立

长度为 k 的合法正整数删去末位后是唯一的合法 k−1 位前缀。它已用掉 k−1 个数字，所以每个前缀恰有 11−k 种延长方式。

时间复杂度为 `O(min(n,10))`，辅助空间为 `O(1)`。

### 边界条件

n 为零时只有零。零不能作为多位数的首位，但可以出现在后续位置。

### Python 3

```python
class Solution:
    def countNumbersWithUniqueDigits(self, n):
        if n == 0:
            return 1
        ans, ways = 10, 9
        for size in range(2, min(n, 10) + 1):
            ways *= 11 - size
            ans += ways
        return ans
```

## C++ 与 Java 的实现细节

把 0 单独计入。一位正数有九种首位，第二位可用零，此后每加一位可选数就少一个。最多十位，时间 O(min(n,10))，空间 O(1)。

### C++

```cpp
class Solution {
public:
    int countNumbersWithUniqueDigits(int n) {
        int ans = 1, ways = 9;
        for (int i = 1; i <= n && i <= 10; i++) {
            ans += ways;
            ways *= 10 - i;
        }
        return ans;
    }
};
```

### Java

```java
class Solution {
    public int countNumbersWithUniqueDigits(int n) {
        int ans = 1, ways = 9;
        for (int i = 1; i <= n && i <= 10; i++) {
            ans += ways;
            ways *= 10 - i;
        }
        return ans;
    }
}
```

## 本地复核

Python 3 通过 2 + 6 组、C++ 通过 2 + 4 组、Java 通过 2 + 4 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
