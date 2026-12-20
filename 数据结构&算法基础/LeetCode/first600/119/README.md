# 119. 杨辉三角 II

简单 · 算法 · [原题](https://leetcode.cn/problems/pascals-triangle-ii/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../118/README.md) · [下一题](../120/README.md)

返回从零开始编号的第 k 行杨辉三角。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/pascals-triangle-ii/submissions/764037233/) | 34/34 | 0 ms | 100.00% | 19.1 MB | 45.56% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 递推相邻组合数

第 i 项是组合数 C(k,i)。用前一项乘以 k−i+1，再除以 i 就得到当前值。

### 为什么成立

相邻组合数的阶乘展开约去公共项后，比值恰为 (k−i+1)/i。首项为一，逐项递推即可。

时间复杂度为 `O(k)，k 为行号`，辅助空间为 `O(1)，不计返回行`。

### 边界条件

乘法必须先于整除。第零行直接返回单个 1。

### Python 3

```python
class Solution:
    def getRow(self, rowIndex):
        row = [1]
        for i in range(1, rowIndex + 1):
            row.append(row[-1] * (rowIndex - i + 1) // i)
        return row
```

## C++ 与 Java 的实现细节

按组合数相邻项的比例计算左半行，同时利用对称性写入右半行。中间乘积用 64 位整数。时间 O(n)，不计结果空间 O(1)。

### C++

```cpp
class Solution {
public:
    vector<int> getRow(int rowIndex) {
        vector<int> row(rowIndex + 1, 1);
        long long x = 1;
        for (int j = 1; j <= rowIndex / 2; j++) {
            x = x * (rowIndex - j + 1) / j;
            row[j] = row[rowIndex - j] = x;
        }
        return row;
    }
};
```

### Java

```java
class Solution {
    public List<Integer> getRow(int rowIndex) {
        Integer[] row = new Integer[rowIndex + 1];
        long x = 1;
        for (int i = 0; i <= rowIndex / 2; i++) {
            if (i > 0)
                x = x * (rowIndex - i + 1) / i;
            row[i] = row[rowIndex - i] = (int) x;
        }
        return Arrays.asList(row);
    }
}
```

## 本地复核

Python 3 通过 3 + 100 组、C++ 通过 3 + 9 组、Java 通过 3 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
