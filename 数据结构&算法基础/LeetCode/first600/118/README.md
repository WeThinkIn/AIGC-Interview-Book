# 118. 杨辉三角

简单 · 算法 · [原题](https://leetcode.cn/problems/pascals-triangle/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../117/README.md) · [下一题](../119/README.md)

返回杨辉三角的前 n 行，首行为单个 1。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/pascals-triangle/submissions/764030388/) | 30/30 | 0 ms | 100.00% | 19 MB | 84.22% |
| [C++](solution.cpp) | [官网通过](https://leetcode.cn/problems/pascals-triangle/submissions/764171642/) | 30/30 | 0 ms | 100.00% | 9.6 MB | 30.87% |
| [Java](Solution.java) | [官网通过](https://leetcode.cn/problems/pascals-triangle/submissions/764171694/) | 30/30 | 1 ms | 99.89% | 42.9 MB | 29.28% |

</div>

## 由上一行相邻两项相加得到下一行

第 i 行需要 i+1 个位置。先将整行初始化为 1，只计算两端之间的格子，每格等于上一行的左上和正上两项之和。

### 为什么成立

边界格只有一种选法。内部组合数满足 C(i,j)=C(i−1,j−1)+C(i−1,j)，用这条关系从上一行可以恢复整行。输出本身就包含 n(n+1)/2 个数。

时间复杂度为 `O(n²)`，辅助空间为 `O(1) 不含输出`。

### 边界条件

每一行需要独立列表。复用同一个可变列表会导致更新当前行时改坏旧结果。

### Python 3

```python
class Solution:
    def generate(self, numRows):
        rows = []
        for i in range(numRows):
            row = [1] * (i + 1)
            for j in range(1, i):
                row[j] = rows[-1][j - 1] + rows[-1][j]
            rows.append(row)
        return rows
```

## C++ 与 Java 的实现细节

每一行的两端固定为一，内部直接读取上一行相邻元素。时间与结果空间 O(n²)，除结果外只需常数额外空间。

### C++

```cpp
class Solution {
public:
    vector<vector<int>> generate(int numRows) {
        vector<vector<int>> out;
        out.reserve(numRows);
        for (int i = 0; i < numRows; i++) {
            out.emplace_back(i + 1, 1);
            for (int j = 1; j < i; j++) out[i][j] = out[i - 1][j - 1] + out[i - 1][j];
        }
        return out;
    }
};
```

### Java

```java
class Solution {
    public List<List<Integer>> generate(int numRows) {
        List<List<Integer>> out = new ArrayList<>(numRows);
        for (int i = 0; i < numRows; i++) {
            List<Integer> row = new ArrayList<>(i + 1);
            row.add(1);
            for (int j = 1; j < i; j++) {
                List<Integer> prev = out.get(i - 1);
                row.add(prev.get(j - 1) + prev.get(j));
            }
            if (i > 0)
                row.add(1);
            out.add(row);
        }
        return out;
    }
}
```

## 本地复核

Python 3 通过 2 + 45 组、C++ 通过 2 + 9 组、Java 通过 2 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
