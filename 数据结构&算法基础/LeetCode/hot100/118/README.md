# 118. 杨辉三角

Hot 100 · 第 82 题 · 动态规划

简单 · 算法 · [原题](https://leetcode.cn/problems/pascals-triangle/) · [Hot 100 目录](../README.md) · [验证记录](verification.json) · [上一题](../70/README.md) · [下一题](../198/README.md)

返回杨辉三角的前 n 行，首行为单个 1。

**数据范围与要求**　要求生成前 1 到 30 行。第一行只有一个 1，第 i 行有 i 项，最多返回 465 个整数。

Python 3 本次推荐[基础解](main.py)。时间击败率并列最高，按内存击败率选出。

C++ 本次推荐[基础解](solution.cpp)。与内存击败率最高的版本相比，时间击败率高 80.05 个百分点，内存击败率低 36.84 个百分点。若优先内存，可看[对照解](alternative.cpp)。

Java 本次推荐[基础解](Solution.java)。与内存击败率最高的版本相比，时间击败率高 0.01 个百分点，内存击败率低 37.86 个百分点。官网显示的耗时均为 1 ms，此处按击败率区分。若优先内存，可看[对照解](Alternative.java)。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3 · 基础解](main.py) | [官网通过](https://leetcode.cn/problems/pascals-triangle/submissions/764030388/) | 30/30 | 0 ms | 100.00% | 19 MB | 84.22% |
| [Python 3 · 对照解](variant.py) | [官网通过](https://leetcode.cn/problems/pascals-triangle/submissions/764234204/) | 30/30 | 0 ms | 100.00% | 19.1 MB | 47.44% |
| [C++ · 基础解](solution.cpp) | [官网通过](https://leetcode.cn/problems/pascals-triangle/submissions/764171642/) | 30/30 | 0 ms | 100.00% | 9.6 MB | 30.87% |
| [C++ · 对照解](alternative.cpp) | [官网通过](https://leetcode.cn/problems/pascals-triangle/submissions/764234237/) | 30/30 | 1 ms | 19.95% | 9.5 MB | 67.70% |
| [Java · 基础解](Solution.java) | [官网通过](https://leetcode.cn/problems/pascals-triangle/submissions/764171694/) | 30/30 | 1 ms | 99.89% | 42.9 MB | 29.28% |
| [Java · 对照解](Alternative.java) | [官网通过](https://leetcode.cn/problems/pascals-triangle/submissions/764234264/) | 30/30 | 1 ms | 99.88% | 42.7 MB | 67.13% |

</div>

## 由上一行相邻两项相加得到下一行

第 i 行需要 i+1 个位置。先将整行初始化为 1，只计算两端之间的格子，每格等于上一行的左上和正上两项之和。

### 手推一例

输入为 `numRows = 4`。

输出 `[[1],[1,1],[1,2,1],[1,3,3,1]]`。

第三行是 [1,2,1]，两组相邻数相加都得到 3。首尾各补一个 1，第四行就是 [1,3,3,1]。

### 为什么成立

边界格只有一种选法。内部组合数满足 C(i,j)=C(i−1,j−1)+C(i−1,j)，用这条关系从上一行可以恢复整行。输出本身就包含 n(n+1)/2 个数。

时间复杂度为 `O(n²)`，辅助空间为 `O(1) 不含输出`。

### 边界条件

每一行需要独立列表。复用同一个可变列表会导致更新当前行时改坏旧结果。

### 如何选解法

要求输出整座三角形时，总共必须写入 n(n+1)/2 个数。利用左右对称可以少算部分位置，仍要写完整行。组合数递推会先乘后除，固定宽度实现要考虑中间乘积可能大于最终系数。

### Python 3 · 基础解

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

## Python 3 · 利用组合数递推和左右对称

从零开始编号，第 i 行第 j 项为 C(i,j)。把左侧上一项乘 (i−j+1) 再除以 j 就得到当前项，同时填充镜像位置。每行只计算左半段，不依赖上一整行。生成 n 行需要 O(n²) 时间，不计返回结果的辅助空间 O(1)。

### Python 3 · 对照解

```python
class Solution:
    def generate(self, numRows):
        rows = []
        for i in range(numRows):
            row = [1] * (i + 1)
            value = 1
            for j in range(1, i // 2 + 1):
                value = value * (i - j + 1) // j
                row[j] = row[i - j] = value
            rows.append(row)
        return rows
```

## C++ 与 Java 的实现细节

每一行的两端固定为一，内部直接读取上一行相邻元素。时间与结果空间 O(n²)，除结果外只需常数额外空间。

### C++ · 基础解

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

## C++ · 利用组合数递推和左右对称

从零开始编号，第 i 行第 j 项为 C(i,j)。把左侧上一项乘 (i−j+1) 再除以 j 就得到当前项，同时填充镜像位置。每行只计算左半段，不依赖上一整行。生成 n 行需要 O(n²) 时间，不计返回结果的辅助空间 O(1)。

### C++ · 对照解

```cpp
class Solution {
public:
    vector<vector<int>> generate(int numRows) {
        vector<vector<int>> rows;
        rows.reserve(numRows);
        for (int i = 0; i < numRows; i++) {
            auto& row = rows.emplace_back(i + 1, 1);
            long long value = 1;
            for (int j = 1; j <= i / 2; j++) {
                value = value * (i - j + 1) / j;
                row[j] = row[i - j] = value;
            }
        }
        return rows;
    }
};
```

## Java 实现

### Java · 基础解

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

## Java · 利用组合数递推和左右对称

从零开始编号，第 i 行第 j 项为 C(i,j)。把左侧上一项乘 (i−j+1) 再除以 j 就得到当前项，同时填充镜像位置。每行只计算左半段，不依赖上一整行。生成 n 行需要 O(n²) 时间，不计返回结果的辅助空间 O(1)。

### Java · 对照解

```java
class Solution {
    public List<List<Integer>> generate(int numRows) {
        List<List<Integer>> result = new ArrayList<>(numRows);
        for (int i = 0; i < numRows; i++) {
            List<Integer> row = new ArrayList<>(i + 1);
            for (int j = 0; j <= i; j++)
                row.add(1);
            long value = 1;
            for (int j = 1; j <= i / 2; j++) {
                value = value * (i - j + 1) / j;
                row.set(j, (int) value);
                row.set(i - j, (int) value);
            }
            result.add(row);
        }
        return result;
    }
}
```

## 本地复核

Python 3 · 基础解 通过 2 + 45 组、Python 3 · 对照解 通过 2 + 45 组、C++ · 基础解 通过 2 + 9 组、C++ · 对照解 通过 2 + 9 组、Java · 基础解 通过 2 + 9 组、Java · 对照解 通过 2 + 9 组。

另用[手推例子](../examples.json)和边界输入逐版复核，这些检查单独统计。

本题另有 30 组输入用于[专项测试](../check_domains.py)。在 Hot 100 目录运行 `python3 -B check_domains.py --only 118` 可复测本题所有版本。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
