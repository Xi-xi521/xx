-- 以图搜图系统 — MySQL 数据库初始化脚本
-- 使用方式: mysql -u root -p123456 < sql/init.sql

CREATE DATABASE IF NOT EXISTS anime_search DEFAULT CHARSET utf8mb4;
USE anime_search;

-- 动漫作品表
CREATE TABLE IF NOT EXISTS anime_works (
    id          INT AUTO_INCREMENT PRIMARY KEY,
    name        VARCHAR(200) NOT NULL COMMENT '作品名称（中文）',
    name_jp     VARCHAR(200) DEFAULT NULL COMMENT '作品名称（日文）',
    name_en     VARCHAR(200) DEFAULT NULL COMMENT '作品名称（英文）',
    season      VARCHAR(50)  DEFAULT NULL COMMENT '季度/篇章',
    year        INT          DEFAULT NULL COMMENT '播出年份',
    created_at  DATETIME     DEFAULT CURRENT_TIMESTAMP,
    UNIQUE KEY uk_name (name)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COMMENT='动漫作品表';

-- 图片标注表
CREATE TABLE IF NOT EXISTS anime_images (
    id            INT AUTO_INCREMENT PRIMARY KEY,
    file_path     VARCHAR(500) NOT NULL COMMENT '相对路径 (image_library/下)',
    work_id       INT          DEFAULT NULL COMMENT '关联作品ID',
    episode       INT          DEFAULT NULL COMMENT '集数',
    timestamp_sec FLOAT        DEFAULT NULL COMMENT '时间戳(秒)',
    similarity_threshold FLOAT DEFAULT 0.85 COMMENT '匹配该图的最低相似度阈值',
    source        ENUM('manual','api_cache') DEFAULT 'manual' COMMENT '标注来源',
    created_at    DATETIME     DEFAULT CURRENT_TIMESTAMP,
    UNIQUE KEY uk_path (file_path),
    FOREIGN KEY (work_id) REFERENCES anime_works(id) ON DELETE SET NULL
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COMMENT='图片标注表';

-- 检索日志表
CREATE TABLE IF NOT EXISTS search_logs (
    id            INT AUTO_INCREMENT PRIMARY KEY,
    query_image   VARCHAR(500) NOT NULL COMMENT '查询图片路径',
    match_source  ENUM('local','api','none') DEFAULT 'none' COMMENT '匹配来源',
    work_id       INT          DEFAULT NULL,
    work_name     VARCHAR(200) DEFAULT NULL,
    similarity    FLOAT        DEFAULT NULL,
    api_response  JSON         DEFAULT NULL COMMENT 'API原始返回',
    cost_ms       INT          DEFAULT NULL COMMENT '耗时(毫秒)',
    created_at    DATETIME     DEFAULT CURRENT_TIMESTAMP
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COMMENT='检索日志表';
