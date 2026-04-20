-- ============================================================
-- Predictive Analytics for Project Cost & Delay Forecasting
-- Database Schema — MySQL
-- College Project | Predictive Analytics Team
-- ============================================================

CREATE DATABASE IF NOT EXISTS project_forecasting;
USE project_forecasting;

-- -------------------------------------------------------
-- TABLE 1: PROJECTS
-- -------------------------------------------------------
CREATE TABLE IF NOT EXISTS projects (
    project_id        INT AUTO_INCREMENT PRIMARY KEY,
    project_name      VARCHAR(200) NOT NULL,
    start_date        DATE NOT NULL,
    planned_end_date  DATE NOT NULL,
    actual_end_date   DATE,
    planned_budget    DECIMAL(15,2) NOT NULL,
    actual_cost       DECIMAL(15,2),
    project_manager   VARCHAR(100),
    department        VARCHAR(100),
    status            ENUM('In Progress', 'Completed', 'Delayed', 'Cancelled') DEFAULT 'In Progress',
    created_at        TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- -------------------------------------------------------
-- TABLE 2: TASKS
-- -------------------------------------------------------
CREATE TABLE IF NOT EXISTS tasks (
    task_id           INT AUTO_INCREMENT PRIMARY KEY,
    project_id        INT NOT NULL,
    task_name         VARCHAR(200) NOT NULL,
    planned_start     DATE NOT NULL,
    planned_end       DATE NOT NULL,
    actual_start      DATE,
    actual_end        DATE,
    planned_hours     DECIMAL(8,2),
    actual_hours      DECIMAL(8,2),
    planned_cost      DECIMAL(12,2),
    actual_cost       DECIMAL(12,2),
    completion_pct    DECIMAL(5,2) DEFAULT 0.00,
    status            ENUM('Not Started','In Progress','Completed','Delayed') DEFAULT 'Not Started',
    FOREIGN KEY (project_id) REFERENCES projects(project_id) ON DELETE CASCADE
);

-- -------------------------------------------------------
-- TABLE 3: RISKS
-- -------------------------------------------------------
CREATE TABLE IF NOT EXISTS risks (
    risk_id           INT AUTO_INCREMENT PRIMARY KEY,
    project_id        INT NOT NULL,
    risk_description  VARCHAR(500),
    risk_category     ENUM('Budget','Schedule','Technical','Resource','External') NOT NULL,
    probability       DECIMAL(3,2) CHECK (probability BETWEEN 0 AND 1),
    impact_score      INT CHECK (impact_score BETWEEN 1 AND 10),
    risk_score        DECIMAL(5,2),   -- probability * impact_score
    mitigation_plan   TEXT,
    identified_date   DATE,
    status            ENUM('Open','Mitigated','Closed') DEFAULT 'Open',
    FOREIGN KEY (project_id) REFERENCES projects(project_id) ON DELETE CASCADE
);

-- -------------------------------------------------------
-- TABLE 4: RESOURCES
-- -------------------------------------------------------
CREATE TABLE IF NOT EXISTS resources (
    resource_id       INT AUTO_INCREMENT PRIMARY KEY,
    resource_name     VARCHAR(100) NOT NULL,
    role              VARCHAR(100),
    hourly_rate       DECIMAL(8,2),
    department        VARCHAR(100),
    availability_pct  DECIMAL(5,2) DEFAULT 100.00
);

-- -------------------------------------------------------
-- TABLE 5: TASK_RESOURCE (Junction Table)
-- -------------------------------------------------------
CREATE TABLE IF NOT EXISTS task_resource (
    id                INT AUTO_INCREMENT PRIMARY KEY,
    task_id           INT NOT NULL,
    resource_id       INT NOT NULL,
    assigned_hours    DECIMAL(8,2),
    actual_hours      DECIMAL(8,2),
    assigned_date     DATE,
    FOREIGN KEY (task_id)     REFERENCES tasks(task_id) ON DELETE CASCADE,
    FOREIGN KEY (resource_id) REFERENCES resources(resource_id) ON DELETE CASCADE
);

-- -------------------------------------------------------
-- TABLE 6: PREDICTIONS (ML Model Output)
-- -------------------------------------------------------
CREATE TABLE IF NOT EXISTS predictions (
    prediction_id     INT AUTO_INCREMENT PRIMARY KEY,
    project_id        INT NOT NULL,
    prediction_date   TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    model_used        VARCHAR(100),
    cost_overrun_pred DECIMAL(15,2),       -- Predicted extra cost
    delay_days_pred   INT,                 -- Predicted delay in days
    cost_overrun_pct  DECIMAL(5,2),        -- Predicted % over budget
    confidence_score  DECIMAL(5,4),        -- Model confidence (0–1)
    actual_overrun    DECIMAL(15,2),       -- Filled after project ends
    actual_delay_days INT,                 -- Filled after project ends
    FOREIGN KEY (project_id) REFERENCES projects(project_id) ON DELETE CASCADE
);

-- -------------------------------------------------------
-- TABLE 7: HISTORICAL_METRICS (for ML training data)
-- -------------------------------------------------------
CREATE TABLE IF NOT EXISTS historical_metrics (
    metric_id             INT AUTO_INCREMENT PRIMARY KEY,
    project_id            INT NOT NULL,
    recorded_date         DATE NOT NULL,
    scope_change_count    INT DEFAULT 0,
    budget_utilization    DECIMAL(5,2),   -- % of budget used so far
    schedule_variance     DECIMAL(8,2),   -- Days ahead or behind schedule
    cost_variance         DECIMAL(12,2),  -- Actual vs planned cost
    team_size             INT,
    risk_count_open       INT DEFAULT 0,
    milestone_hit_rate    DECIMAL(5,2),   -- % of milestones hit on time
    FOREIGN KEY (project_id) REFERENCES projects(project_id) ON DELETE CASCADE
);

-- -------------------------------------------------------
-- SAMPLE DATA
-- -------------------------------------------------------

INSERT INTO projects VALUES
(1,'ERP System Upgrade','2023-01-10','2023-07-10','2023-08-15',500000,580000,'Rahul Sharma','IT','Completed'),
(2,'Mobile App Launch','2023-03-01','2023-09-01','2023-10-20',300000,340000,'Priya Singh','Product','Completed'),
(3,'Data Warehouse Build','2023-06-01','2023-12-01',NULL,800000,720000,'Amit Verma','Data','In Progress'),
(4,'Website Redesign','2023-02-15','2023-05-15','2023-05-10',120000,115000,'Neha Gupta','Marketing','Completed'),
(5,'AI Chatbot Integration','2023-08-01','2024-02-01',NULL,450000,500000,'Rohit Mehta','IT','Delayed'),
(6,'Supply Chain Automation','2023-04-01','2023-10-01','2023-11-30',600000,680000,'Sunita Rao','Operations','Completed'),
(7,'HR Portal Development','2023-07-01','2023-11-01','2023-10-25',200000,195000,'Vijay Kumar','HR','Completed'),
(8,'Cloud Migration','2023-09-01','2024-03-01',NULL,1000000,950000,'Kavya Nair','IT','In Progress');

INSERT INTO resources VALUES
(1,'Dev A','Senior Developer',850,'IT',100),
(2,'Dev B','Junior Developer',500,'IT',100),
(3,'PM C','Project Manager',900,'Management',80),
(4,'QA D','QA Engineer',600,'IT',100),
(5,'Analyst E','Data Analyst',750,'Data',100);

INSERT INTO historical_metrics (project_id, recorded_date, scope_change_count, budget_utilization, schedule_variance, cost_variance, team_size, risk_count_open, milestone_hit_rate) VALUES
(1,'2023-04-10',3,65.0,-15,25000,8,4,70.0),
(1,'2023-07-10',5,116.0,-35,80000,8,6,60.0),
(2,'2023-06-01',2,55.0,-10,15000,5,3,75.0),
(2,'2023-09-01',4,113.3,-49,40000,5,5,65.0),
(3,'2023-09-01',1,45.0,10,-20000,12,2,85.0),
(4,'2023-04-15',0,48.0,5,-2000,4,1,90.0),
(5,'2023-11-01',6,66.7,-30,50000,10,7,55.0),
(6,'2023-07-01',4,58.3,-20,30000,9,5,68.0),
(7,'2023-09-01',1,75.0,7,-5000,6,1,88.0),
(8,'2023-12-01',2,47.5,15,-25000,15,3,82.0);
