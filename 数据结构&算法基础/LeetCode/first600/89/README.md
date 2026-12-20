# 89. 格雷编码

中等 · 算法 · [原题](https://leetcode.cn/problems/gray-code/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../88/README.md) · [下一题](../90/README.md)

生成从 0 开始、首尾及相邻项都只差一位的 n 位整数排列。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/gray-code/submissions/764035908/) | 16/16 | 7 ms | 73.54% | 22.4 MB | 40.74% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 把普通二进制序号映射为反射格雷码

依次枚举 0 到 2ⁿ−1，每项与自身右移一位的结果异或。

### 为什么成立

相邻整数异或得到若干连续的低位 1，再与右移一位的结果异或就只剩其中最高的一位。编码可从高位逐位反推原值，所以不会重复。最后一项只有最高位是 1，也和 0 相邻。

时间复杂度为 `O(2ⁿ)`，辅助空间为 `O(1)，不含输出`。

### 边界条件

别只检查相邻两项。题目还要求最后一项和第一项只差一位，并且所有值都在 n 位范围内。

### Python 3

```python
class Solution:
    def grayCode(self, n: int) -> list[int]:
        return [i ^ (i >> 1) for i in range(1 << n)]
```

## C++ 与 Java 的实现细节

对每个整数与自身右移一位的结果求异或。相邻整数变化的一串低位只留下最高变化位，因此相邻编码仅差一位。时间 O(2ⁿ)，除结果外只用常数空间。

### C++

```cpp
class Solution {
public:
    vector<int> grayCode(int n) {
        vector<int> out(1 << n);
        for (int i = 0; i < out.size(); i++) out[i] = i ^ (i >> 1);
        return out;
    }
};
```

### Java

```java
class Solution {
    public List<Integer> grayCode(int n) {
        List<Integer> out = new ArrayList<>(1 << n);
        for (int i = 0; i < (1 << n); i++) out.add(i ^ (i >> 1));
        return out;
    }
}
```

## 本地复核

Python 3 通过 2 + 16 组、C++ 通过 2 + 9 组、Java 通过 2 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
