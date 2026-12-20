# 201. 数字范围按位与

中等 · 算法 · [原题](https://leetcode.cn/problems/bitwise-and-of-numbers-range/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../200/README.md) · [下一题](../202/README.md)

求闭区间中所有整数的按位与。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/bitwise-and-of-numbers-range/submissions/764042130/) | 8272/8272 | 2 ms | 80.47% | 19.1 MB | 43.57% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 从右端点逐次消去最低的一位 1

反复用右端点与其减一的结果做按位与，每次消去最低的一个 1，直到不再大于左端点。

### 为什么成立

左右端点最高不同位以下的后缀在区间内必然经过全零，按位与只能保留相同的高位前缀。右端点消去该不同位后首次不大于左端点，恰好剩下公共前缀。

时间复杂度为 `O(log(right+1))`，辅助空间为 `O(1)`。

### 边界条件

两端点相等时无需消位。左端点为零时结果自然归零。

### Python 3

```python
class Solution:
    def rangeBitwiseAnd(self, left, right):
        while right > left:
            right &= right - 1
        return right
```

## C++ 与 Java 的实现细节

区间跨过某一低位的翻转时，该位必有零。连续清除右端最低置位直到不再大于左端，余下即公共前缀。上界 31 次操作，额外空间 O(1)。

### C++

```cpp
class Solution {
public:
    int rangeBitwiseAnd(int left, int right) {
        while (right > left) right &= right - 1;
        return right;
    }
};
```

### Java

```java
class Solution {
    public int rangeBitwiseAnd(int left, int right) {
        while (right > left) right &= right - 1;
        return right;
    }
}
```

## 本地复核

Python 3 通过 3 + 100 组、C++ 通过 3 + 9 组、Java 通过 3 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
